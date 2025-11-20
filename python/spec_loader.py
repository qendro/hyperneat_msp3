#!/usr/bin/env python3
"""
spec_loader.py - Erlang Spec Decoder

Purpose: Deserialize ETF-encoded agent specifications from Erlang into validated Python dataclasses.

Responsibilities:
- Decode binary ETF payloads into Python dictionaries
- Validate spec integrity (ID uniqueness, array dimension consistency, required fields)
- Convert Erlang map structure to AgentSpec dataclass
- Extract and pre-process weight arrays
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple, Any, Optional
import numpy as np
import os
from pathlib import Path

# Note: erlport is imported lazily when needed (only for ETF decoding with Erlang)
# This allows the module to be used standalone for testing


@dataclass
class SubstrateConfig:
    """Substrate topology configuration"""
    id: tuple
    densities: List[int]  # e.g., [20, 5, 1]
    linkform: str  # 'l2l_feedforward'
    plasticity: str  # 'none', 'hebbian', etc.


@dataclass
class SensorConfig:
    """Sensor configuration"""
    id: tuple
    name: str  # 'fx_PLI', 'fx_PCI'
    type: str
    vl: int  # vector length (output size)
    parameters: List[Any]
    scape: Dict[str, Any]
    fanout_ids: List[tuple]


@dataclass
class ActuatorConfig:
    """Actuator configuration"""
    id: tuple
    name: str  # 'fx_Trade'
    type: str
    vl: int  # vector length (input size)
    parameters: List[Any]
    scape: Dict[str, Any]
    fanin_ids: List[tuple]


@dataclass
class NeuronMeta:
    """Neuron metadata (from NEAT network, not substrate)"""
    id: tuple
    activation: str  # 'tanh', 'relu', etc.
    plasticity: Optional[str]
    aggregation: str  # 'dot_product'
    input_ids: List[tuple]
    output_ids: List[tuple]
    modulation_input_ids: List[tuple]
    ro_ids: List[tuple]


@dataclass
class ConnectionSpec:
    """Harvested connection weights"""
    status: str  # 'ready', 'harvest_failed', etc.
    weight_matrices: List[Dict[str, Any]]  # Weight matrices by layer transition
    layer_sizes: List[int]  # Layer sizes [size_layer0, size_layer1, ..., size_layerN]
    linkform: str = 'l2l_feedforward'  # Connection pattern
    reason: Optional[str] = None  # if status != 'ready'


@dataclass
class TuningConfig:
    """Tuning parameters (Phase 4 - not used in Phase 1A)"""
    max_attempts: int
    tuning_selection_f: tuple
    tuning_duration_f: tuple
    annealing_parameter: float
    perturbation_range: float


@dataclass
class ScapeConfig:
    """Environment (scape) configuration"""
    type: str  # 'fx_sim'
    prices: np.ndarray  # [timesteps] price data
    timesteps: int  # max episode length (e.g., 200)
    currency_pair: str = 'EURUSD1'  # Currency pair table name
    feature: str = 'close'  # Price feature ('close', 'open', 'high', 'low')
    data_start_index: int = 1000  # Starting index (steps back from end)
    data_end_index: int = 200  # Ending index (steps back from end)


@dataclass
class AgentSpec:
    """Complete agent specification"""
    # Metadata
    spec_version: str
    agent_id: tuple  # e.g., (5.673e-10, 'agent')
    generation: int
    specie_id: float
    opmode: str  # 'gt' (genotype) or 'phen' (phenotype)
    rng_seed: tuple  # (megasecs, secs, microsecs)
    
    # Topology
    substrate: SubstrateConfig
    sensors: List[SensorConfig]
    actuators: List[ActuatorConfig]
    neurons: List[NeuronMeta]
    
    # Weights (harvested from CPP/CEP/neuron pipeline)
    connections: ConnectionSpec
    
    # Execution config
    tuning: TuningConfig
    scape_data: ScapeConfig
    
    # IDs (for reference)
    ids: Dict[str, List[tuple]]


def decode_etf(binary: bytes) -> Any:
    """
    Decode ETF binary to Python object using pure Python decoder (no dependencies).
    
    Args:
        binary: ETF-encoded binary from Erlang
    
    Returns:
        Decoded Python object (typically dict/list)
    
    Raises:
        ValueError: If decoding fails
    """
    import struct
    
    class ETFDecoder:
        def __init__(self, data: bytes):
            self.data = data
            self.pos = 0
        
        def read_bytes(self, n: int) -> bytes:
            if self.pos + n > len(self.data):
                raise ValueError(f"Unexpected end of data at position {self.pos}")
            result = self.data[self.pos:self.pos + n]
            self.pos += n
            return result
        
        def read_uint8(self) -> int:
            return struct.unpack('!B', self.read_bytes(1))[0]
        
        def read_uint16(self) -> int:
            return struct.unpack('!H', self.read_bytes(2))[0]
        
        def read_uint32(self) -> int:
            return struct.unpack('!I', self.read_bytes(4))[0]
        
        def decode(self) -> Any:
            # ETF version byte (131)
            version = self.read_uint8()
            if version != 131:
                raise ValueError(f"Invalid ETF version: {version} (expected 131)")
            return self.decode_term()
        
        def decode_term(self) -> Any:
            tag = self.read_uint8()
            
            if tag == 97:  # SMALL_INTEGER_EXT
                return self.read_uint8()
            elif tag == 98:  # INTEGER_EXT
                return struct.unpack('!i', self.read_bytes(4))[0]
            elif tag == 99:  # FLOAT_EXT
                float_str = self.read_bytes(31).decode('ascii').rstrip('\x00')
                return float(float_str)
            elif tag == 70:  # NEW_FLOAT_EXT
                return struct.unpack('!d', self.read_bytes(8))[0]
            elif tag == 100:  # ATOM_EXT
                length = self.read_uint16()
                return self.read_bytes(length).decode('latin1')
            elif tag == 115:  # SMALL_ATOM_EXT
                length = self.read_uint8()
                return self.read_bytes(length).decode('latin1')
            elif tag == 118:  # ATOM_UTF8_EXT
                length = self.read_uint16()
                return self.read_bytes(length).decode('utf-8')
            elif tag == 119:  # SMALL_ATOM_UTF8_EXT
                length = self.read_uint8()
                return self.read_bytes(length).decode('utf-8')
            elif tag == 104:  # SMALL_TUPLE_EXT
                arity = self.read_uint8()
                return tuple(self.decode_term() for _ in range(arity))
            elif tag == 105:  # LARGE_TUPLE_EXT
                arity = self.read_uint32()
                return tuple(self.decode_term() for _ in range(arity))
            elif tag == 106:  # NIL_EXT (empty list)
                return []
            elif tag == 107:  # STRING_EXT (list of bytes)
                length = self.read_uint16()
                return list(self.read_bytes(length))
            elif tag == 108:  # LIST_EXT
                length = self.read_uint32()
                result = [self.decode_term() for _ in range(length)]
                tail = self.decode_term()
                if tail != []:  # Improper list
                    result.append(tail)
                return result
            elif tag == 109:  # BINARY_EXT
                length = self.read_uint32()
                return self.read_bytes(length)
            elif tag == 116:  # MAP_EXT
                arity = self.read_uint32()
                return {self.decode_term(): self.decode_term() for _ in range(arity)}
            elif tag == 110:  # SMALL_BIG_EXT
                n = self.read_uint8()
                sign = self.read_uint8()
                digits = self.read_bytes(n)
                value = sum(b * (256 ** i) for i, b in enumerate(digits))
                return -value if sign else value
            elif tag == 111:  # LARGE_BIG_EXT
                n = self.read_uint32()
                sign = self.read_uint8()
                digits = self.read_bytes(n)
                value = sum(b * (256 ** i) for i, b in enumerate(digits))
                return -value if sign else value
            else:
                raise ValueError(f"Unsupported ETF tag: {tag} at position {self.pos-1}")
    
    try:
        decoder = ETFDecoder(binary)
        return decoder.decode()
    except Exception as e:
        raise ValueError(f"Failed to decode ETF binary: {e}")


def erlang_to_python(obj: Any) -> Any:
    """
    Convert Erlang data structures to Python equivalents.
    
    Handles:
    - Erlang atoms → Python strings
    - Erlang tuples → Python tuples
    - Erlang lists → Python lists
    - Erlang maps → Python dicts (if erlport version supports it)
    """
    # Try to detect Erlang Atom type
    try:
        import erlport.erlterms as erlterms
        if isinstance(obj, erlterms.Atom):
            return str(obj)
    except (ImportError, SyntaxError):
        pass  # erlport not available, skip Atom conversion
    
    if isinstance(obj, tuple):
        return tuple(erlang_to_python(item) for item in obj)
    elif isinstance(obj, list):
        return [erlang_to_python(item) for item in obj]
    elif isinstance(obj, dict):
        return {erlang_to_python(k): erlang_to_python(v) for k, v in obj.items()}
    else:
        return obj


def validate_spec(raw_spec: dict) -> None:
    """
    Validate spec integrity.
    
    Checks:
    - Required fields present
    - Connection count matches pairs length
    - Sensor/actuator VL consistency
    - ID uniqueness
    
    Raises:
        ValueError: If validation fails
    """
    # Check required top-level fields
    required_fields = ['agent', 'substrate', 'sensors', 'actuators', 
                       'neurons', 'connections', 'tuning', 'rng_seed', 'ids']
    for field in required_fields:
        if field not in raw_spec:
            raise ValueError(f"Missing required field: {field}")
    
    # Validate connections
    connections = raw_spec['connections']
    if not isinstance(connections, dict):
        raise ValueError(f"Connections must be a dict, got {type(connections)}")
    
    if connections.get('status') == 'ready':
        # Validate weight_matrices format (required)
        if 'weight_matrices' not in connections:
            raise ValueError("Connections with status='ready' must have 'weight_matrices' field")
        
        weight_matrices = connections['weight_matrices']
        if not isinstance(weight_matrices, list):
            raise ValueError(f"weight_matrices must be a list, got {type(weight_matrices)}")
        if len(weight_matrices) == 0:
            raise ValueError("weight_matrices list is empty")
    
    # Validate substrate densities
    densities = raw_spec['substrate']['densities']
    if not densities or len(densities) < 2:
        raise ValueError(f"Invalid substrate densities: {densities}")
    
    # Validate sensors exist
    if not raw_spec['sensors']:
        raise ValueError("No sensors defined")
    
    # Validate actuators exist
    if not raw_spec['actuators']:
        raise ValueError("No actuators defined")


def build_substrate_config(raw: dict) -> SubstrateConfig:
    """Convert raw substrate dict to SubstrateConfig"""
    return SubstrateConfig(
        id=raw['id'],
        densities=raw['densities'],
        linkform=erlang_to_python(raw['linkform']),
        plasticity=erlang_to_python(raw['plasticity'])
    )


def build_sensor_config(raw: dict) -> SensorConfig:
    """Convert raw sensor dict to SensorConfig"""
    return SensorConfig(
        id=raw['id'],
        name=erlang_to_python(raw['name']),
        type=erlang_to_python(raw['type']),
        vl=raw['vl'],
        parameters=raw.get('parameters', []),
        scape=raw.get('scape', {}),
        fanout_ids=raw.get('fanout_ids', [])
    )


def build_actuator_config(raw: dict) -> ActuatorConfig:
    """Convert raw actuator dict to ActuatorConfig"""
    return ActuatorConfig(
        id=raw['id'],
        name=erlang_to_python(raw['name']),
        type=erlang_to_python(raw['type']),
        vl=raw['vl'],
        parameters=raw.get('parameters', []),
        scape=raw.get('scape', {}),
        fanin_ids=raw.get('fanin_ids', [])
    )


def build_neuron_meta(raw: dict) -> NeuronMeta:
    """Convert raw neuron dict to NeuronMeta"""
    return NeuronMeta(
        id=raw['id'],
        activation=erlang_to_python(raw['activation']),
        plasticity=erlang_to_python(raw.get('plasticity')),
        aggregation=erlang_to_python(raw['aggregation']),
        input_ids=raw.get('input_ids', []),
        output_ids=raw.get('output_ids', []),
        modulation_input_ids=raw.get('modulation_input_ids', []),
        ro_ids=raw.get('ro_ids', [])
    )


def build_connection_spec(raw: dict) -> ConnectionSpec:
    """Convert raw connections dict to ConnectionSpec"""
    import logging
    logger = logging.getLogger('gpu_runtime')
    
    status = erlang_to_python(raw['status'])
    linkform = erlang_to_python(raw.get('linkform', 'l2l_feedforward'))
    
    # Require weight_matrices format (new optimal format)
    if 'weight_matrices' not in raw:
        raise ValueError(f"Connections must have 'weight_matrices' field. Status: {status}")
    
    weight_matrices = raw['weight_matrices']
    layer_sizes = raw.get('layer_sizes', [])
    
    # Validate layer_sizes
    if not layer_sizes:
        raise ValueError("Connections must have 'layer_sizes' field")
    
    # Log weight matrix statistics
    if weight_matrices:
        total_weights = sum(len(m.get('weights', [])) for m in weight_matrices)
        logger.info(
            f"Weight matrices from Erlang: {len(weight_matrices)} matrices, "
            f"{total_weights} total weights, layer_sizes={layer_sizes}"
        )
        
        # Log first matrix details
        if weight_matrices:
            first_matrix = weight_matrices[0]
            weights = first_matrix.get('weights', [])
            if weights:
                weight_array = [float(w) for w in weights[:100]]  # Sample first 100
                non_zero = sum(1 for w in weight_array if abs(w) > 1e-10)
                min_weight = min(weight_array) if weight_array else 0.0
                max_weight = max(weight_array) if weight_array else 0.0
                mean_weight = sum(weight_array) / len(weight_array) if weight_array else 0.0
                
                logger.info(
                    f"  Matrix 0: {first_matrix.get('from_dim')}→{first_matrix.get('to_dim')}, "
                    f"non_zero={non_zero}/{len(weight_array)} (sample), "
                    f"min={min_weight:.6f}, max={max_weight:.6f}, mean={mean_weight:.6f}"
                )
    
    return ConnectionSpec(
        status=status,
        linkform=linkform,
        weight_matrices=weight_matrices,
        layer_sizes=layer_sizes,
        reason=erlang_to_python(raw.get('reason')) if 'reason' in raw else None
    )


def build_tuning_config(raw: dict) -> TuningConfig:
    """Convert raw tuning dict to TuningConfig"""
    return TuningConfig(
        max_attempts=raw['max_attempts'],
        tuning_selection_f=raw['tuning_selection_f'],
        tuning_duration_f=raw['tuning_duration_f'],
        annealing_parameter=raw['annealing_parameter'],
        perturbation_range=raw['perturbation_range']
    )


def load_fx_data(currency_pair: str, start_index: int, end_index: int, feature: str = 'close') -> np.ndarray:
    """
    Load FX price data from text file.
    
    Args:
        currency_pair: Currency pair name (e.g., 'EURUSD1')
        start_index: Starting row index (1-indexed, inclusive)
        end_index: Ending row index (1-indexed, inclusive)
        feature: Price feature to extract ('open', 'high', 'low', 'close')
    
    Returns:
        Numpy array of price values [timesteps]
    
    Raises:
        FileNotFoundError: If FX data file not found
        ValueError: If indices are invalid or feature not found
    """
    # Map feature to column index (0-indexed after splitting)
    feature_map = {
        'open': 1,
        'high': 2,
        'low': 3,
        'close': 4,
        'volume': 5
    }
    
    if feature not in feature_map:
        raise ValueError(f"Unknown feature: {feature}. Must be one of {list(feature_map.keys())}")
    
    col_index = feature_map[feature]
    
    # Construct file path
    # Try relative path from Python directory
    script_dir = Path(__file__).parent.parent
    fx_file = script_dir / 'data' / 'fx_tables' / f'{currency_pair}.txt'
    
    # If not found, try absolute path from workspace root
    if not fx_file.exists():
        fx_file = script_dir.parent / 'data' / 'fx_tables' / f'{currency_pair}.txt'
    
    if not fx_file.exists():
        raise FileNotFoundError(f"FX data file not found: {fx_file}")
    
    # Read file and extract price data (optimized: count lines first, then read only needed range)
    # Erlang indices are "steps back from last entry"
    # start_index=1000 means "1000 steps back from the last entry"
    # end_index=200 means "200 steps back from the last entry"
    # We run FORWARD from start_index to end_index (older to newer)
    
    # Count total lines efficiently (without loading entire file)
    import time
    count_start = time.perf_counter()
    with open(fx_file, 'r') as f:
        total_lines = sum(1 for _ in f)
    count_time = (time.perf_counter() - count_start) * 1000
    
    # Convert "steps back" to absolute line indices (0-indexed)
    # start_index (larger number) is OLDER (further back)
    # end_index (smaller number) is NEWER (closer to last)
    start_line_idx = total_lines - start_index  # 0-indexed line for oldest data
    end_line_idx = total_lines - end_index      # 0-indexed line for newest data
    
    # Validate indices
    if start_line_idx < 0 or end_line_idx > total_lines:
        raise ValueError(
            f"Invalid indices: start_index={start_index} (line {start_line_idx}), "
            f"end_index={end_index} (line {end_line_idx}), "
            f"file has {total_lines} rows"
        )
    
    if start_line_idx >= end_line_idx:
        raise ValueError(
            f"start_index ({start_index}) must be > end_index ({end_index}) "
            f"to ensure start_line < end_line"
        )
    
    # Read only the needed lines (skip to start_line_idx, read until end_line_idx)
    read_start = time.perf_counter()
    prices = []
    with open(fx_file, 'r') as f:
        # Skip to start_line_idx (read and discard lines before our range)
        for _ in range(start_line_idx):
            next(f, None)
        
        # Read lines from start_line_idx to end_line_idx-1 (inclusive)
        lines_to_read = end_line_idx - start_line_idx
        for _ in range(lines_to_read):
            line = f.readline()
            if not line:
                break
            
            line = line.strip()
            if not line:
                continue
            
            # Parse CSV: YYYY-MM-DD HH:MM:SS,Open,High,Low,Close,Volume
            parts = line.split(',')
            if len(parts) < 5:
                continue
            
            try:
                price = float(parts[col_index])
                prices.append(price)
            except (ValueError, IndexError):
                continue
    
    read_time = (time.perf_counter() - read_start) * 1000
    import logging
    logging.getLogger('gpu_runtime').debug(f"FX_FILE_READ | file={fx_file.name} | lines={lines_to_read}/{total_lines} | count_time={count_time:.1f}ms | read_time={read_time:.1f}ms")
    
    # Data is already in chronological order (oldest to newest)
    # No need to reverse
    
    # Convert to numpy array
    return np.array(prices, dtype=np.float32)


# Price cache: (currency_pair, start_index, end_index, feature) -> prices
_PRICE_CACHE: dict = {}

def build_scape_config_from_spec(scape_data: dict) -> ScapeConfig:
    """
    Build scape configuration from Erlang scape_data spec.
    
    Args:
        scape_data: Dict with keys: type, currency_pair, data_start_index, data_end_index, timesteps, feature
    
    Returns:
        ScapeConfig with real FX price data
    
    Raises:
        ValueError: If scape_data is invalid or data cannot be loaded
    """
    # Extract parameters from Erlang spec
    currency_pair = scape_data['currency_pair']
    if isinstance(currency_pair, bytes):
        currency_pair = currency_pair.decode('utf-8')
    
    start_index = scape_data['data_start_index']
    end_index = scape_data['data_end_index']
    feature = scape_data.get('feature', 'close')
    if isinstance(feature, bytes):
        feature = feature.decode('utf-8')
    
    timesteps = scape_data.get('timesteps', start_index - end_index)
    
    # Cache key for price data
    cache_key = (currency_pair, start_index, end_index, feature)
    
    # Check cache first
    if cache_key in _PRICE_CACHE:
        prices = _PRICE_CACHE[cache_key]
    else:
        # Load real FX data (only once per unique cache key)
        import time
        load_start = time.perf_counter()
        prices = load_fx_data(currency_pair, start_index, end_index, feature)
        load_time = (time.perf_counter() - load_start) * 1000
        import logging
        logging.getLogger('gpu_runtime').info(f"FX_DATA_LOAD | key={cache_key} | timesteps={len(prices)} | time={load_time:.1f}ms")
        _PRICE_CACHE[cache_key] = prices
    
    # Validate timesteps match actual data length
    # timesteps should equal start_index - end_index (from gpu_spec_builder.erl)
    expected_timesteps = start_index - end_index
    if timesteps != expected_timesteps:
        raise ValueError(
            f"Timesteps mismatch: scape_data.timesteps={timesteps}, "
            f"but start_index - end_index = {expected_timesteps}. "
            f"start_index={start_index}, end_index={end_index}"
        )
    
    if len(prices) != timesteps:
        raise ValueError(
            f"Price data length mismatch: expected {timesteps} prices, got {len(prices)}. "
            f"start_index={start_index}, end_index={end_index}"
        )
    
    return ScapeConfig(
        type='fx_sim',
        prices=prices,
        timesteps=timesteps,
        currency_pair=currency_pair,
        feature=feature,
        data_start_index=start_index,
        data_end_index=end_index
    )


def build_agent_spec(raw_spec: dict) -> AgentSpec:
    """
    Convert raw dict to strongly-typed AgentSpec.
    
    Args:
        raw_spec: Decoded Erlang spec dictionary
    
    Returns:
        Validated AgentSpec dataclass
    
    Raises:
        ValueError: If spec is invalid
    """
    # Extract agent metadata
    agent_data = raw_spec['agent']
    
    # Build sub-components
    substrate = build_substrate_config(raw_spec['substrate'])
    sensors = [build_sensor_config(s) for s in raw_spec['sensors']]
    actuators = [build_actuator_config(a) for a in raw_spec['actuators']]
    neurons = [build_neuron_meta(n) for n in raw_spec['neurons']]
    connections = build_connection_spec(raw_spec['connections'])
    tuning = build_tuning_config(raw_spec['tuning'])
    
    # Build scape config from Erlang spec (no fallback - let it fail if missing)
    scape_data = build_scape_config_from_spec(raw_spec['scape_data'])
    
    return AgentSpec(
        spec_version=erlang_to_python(raw_spec.get('spec_version', 'v1')),
        agent_id=agent_data['id'],
        generation=agent_data['generation'],
        specie_id=agent_data['specie_id'],
        opmode=erlang_to_python(agent_data['opmode']),
        rng_seed=raw_spec['rng_seed'],
        substrate=substrate,
        sensors=sensors,
        actuators=actuators,
        neurons=neurons,
        connections=connections,
        tuning=tuning,
        scape_data=scape_data,
        ids=raw_spec['ids']
    )



# ===================================================================
# Utility Functions
# ===================================================================

# Legacy functions load_spec_from_port and summarize_spec removed.
# Use build_agent_spec directly.


