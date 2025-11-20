#!/usr/bin/env python3
"""
batched_sensors.py - Flexible GPU-Native Sensor System

Purpose: Extensible sensor system that matches Erlang's flexibility:
- Configurable table (currency pair)
- Configurable feature (close, open, high, low)
- Configurable historical window (start_index, end_index)
- All operations on GPU (no CPU calls during execution)

Responsibilities:
- PriceDataProvider: Centralized GPU tensor cache for price data
- FlexibleSensorModule: Base class for flexible sensors
- Sensor implementations: PLI, PCI, Internal (and extensible)
- SensorFactory: Factory for creating sensors with shared price provider
"""

from abc import ABC, abstractmethod
from typing import Dict, Type, Any, List, Tuple
from pathlib import Path
import torch
import numpy as np


# ===================================================================
# Price Data Provider (GPU Tensor Cache)
# ===================================================================

class PriceDataProvider:
    """
    Centralized provider for price data on GPU.
    Loads data once per table/feature, caches as GPU tensors.
    Provides GPU tensor access (no CPU calls during execution).
    """
    
    def __init__(self, device: str = 'mps'):
        """
        Initialize price data provider.
        
        Args:
            device: Target device ('mps', 'cuda', 'cpu')
        """
        self.device = device
        # Cache: (table_name, feature) -> [total_timesteps] GPU tensor
        # Stores full price arrays, slices extracted on-demand
        self._cache: Dict[Tuple[str, str], torch.Tensor] = {}
    
    def get_price_data(
        self, 
        table_name: str, 
        feature: str, 
        start_index: int, 
        end_index: int
    ) -> torch.Tensor:
        """
        Get price data as GPU tensor for specified window.
        
        Args:
            table_name: Currency pair table (e.g., 'EURUSD1')
            feature: Price feature ('close', 'open', 'high', 'low')
            start_index: Starting index (steps back from end, inclusive)
            end_index: Ending index (steps back from end, inclusive)
        
        Returns:
            [timesteps] GPU tensor of prices for the specified window
        
        Note:
            - Full price data is cached on GPU (loaded once per table/feature)
            - Window extraction is done on GPU (no CPU calls)
        """
        # Check cache for full price data
        cache_key = (table_name, feature)
        if cache_key not in self._cache:
            # Load from file (CPU: one-time operation)
            full_prices = self._load_full_price_data(table_name, feature)
            self._cache[cache_key] = torch.tensor(
                full_prices, device=self.device, dtype=torch.float32
            )
        
        # Get full price tensor from cache
        full_prices = self._cache[cache_key]
        total_timesteps = len(full_prices)
        
        # Convert "steps back" indices to absolute indices
        # start_index (larger) = older data (further back)
        # end_index (smaller) = newer data (closer to end)
        start_abs = total_timesteps - start_index
        end_abs = total_timesteps - end_index
        
        # Validate indices
        if start_abs < 0 or end_abs > total_timesteps:
            raise ValueError(
                f"Invalid indices: start_index={start_index} (abs={start_abs}), "
                f"end_index={end_index} (abs={end_abs}), "
                f"total_timesteps={total_timesteps}"
            )
        
        if start_abs >= end_abs:
            raise ValueError(
                f"start_index ({start_index}) must be > end_index ({end_index}) "
                f"to ensure start_abs < end_abs"
            )
        
        # Extract slice (all on GPU, no CPU calls)
        return full_prices[start_abs:end_abs]
    
    def _load_full_price_data(self, table_name: str, feature: str) -> np.ndarray:
        """
        Load full price data from file (CPU operation, done once per table/feature).
        
        Args:
            table_name: Currency pair table (e.g., 'EURUSD1')
            feature: Price feature ('close', 'open', 'high', 'low')
        
        Returns:
            Numpy array of all prices for the feature (chronological order: oldest to newest)
        """
        # Construct file path
        script_dir = Path(__file__).parent.parent
        fx_file = script_dir / 'data' / 'fx_tables' / f'{table_name}.txt'
        
        if not fx_file.exists():
            raise FileNotFoundError(f"FX data file not found: {fx_file}")
        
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
        
        # Read entire file and extract prices
        prices = []
        with open(fx_file, 'r') as f:
            for line in f:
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
        
        # Data is already in chronological order (oldest to newest)
        return np.array(prices, dtype=np.float32)
    
    def clear_cache(self):
        """Clear price data cache (useful for memory management)."""
        self._cache.clear()
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            'num_entries': len(self._cache),
            'total_elements': sum(t.nelement() for t in self._cache.values()),
            'total_memory_mb': sum(
                t.nelement() * t.element_size() / (1024 * 1024)
                for t in self._cache.values()
            )
        }


# ===================================================================
# Flexible Sensor Base Class
# ===================================================================

class FlexibleSensorModule(ABC):
    """
    Base class for flexible GPU-native sensors.
    Matches Erlang sensor flexibility: table, feature, window, parameters.
    
    All sensors inherit from this and implement sense() method.
    Price data is loaded once and accessed via GPU tensors.
    """
    
    def __init__(
        self, 
        config: Dict[str, Any], 
        price_provider: PriceDataProvider, 
        scape_data: Any,
        device: str = 'mps'
    ):
        """
        Initialize sensor with flexible configuration.
        
        Args:
            config: Sensor configuration dict with:
                - name: Sensor name (e.g., 'fx_PLI')
                - vl: Vector length (output size)
                - parameters: Sensor-specific parameters
            price_provider: PriceDataProvider instance
            scape_data: ScapeConfig or dict with:
                - currency_pair: Currency pair table (e.g., 'EURUSD1')
                - feature: Price feature ('close', 'open', 'high', 'low')
                - data_start_index: Starting index (steps back from end)
                - data_end_index: Ending index (steps back from end)
            device: Target device ('mps', 'cuda', 'cpu')
        """
        self.config = config
        self.name = config['name']
        self.vl = config['vl']
        self.parameters = config.get('parameters', [])
        self.device = device
        self.price_provider = price_provider
        
        # Extract scape configuration (flexible table/feature/window)
        if hasattr(scape_data, 'currency_pair'):
            # ScapeConfig dataclass
            self.table_name = scape_data.currency_pair
            self.feature = getattr(scape_data, 'feature', 'close')
            self.data_start_index = getattr(scape_data, 'data_start_index', 1000)
            self.data_end_index = getattr(scape_data, 'data_end_index', 200)
        elif isinstance(scape_data, dict):
            # Dict format
            self.table_name = scape_data.get('currency_pair', 'EURUSD1')
            self.feature = scape_data.get('feature', 'close')
            self.data_start_index = scape_data.get('data_start_index', 1000)
            self.data_end_index = scape_data.get('data_end_index', 200)
        else:
            # Fallback: try to extract from scape_data attributes
            self.table_name = getattr(scape_data, 'currency_pair', 'EURUSD1')
            self.feature = getattr(scape_data, 'feature', 'close')
            self.data_start_index = getattr(scape_data, 'data_start_index', 1000)
            self.data_end_index = getattr(scape_data, 'data_end_index', 200)
        
        # Handle string/bytes conversion
        if isinstance(self.table_name, bytes):
            self.table_name = self.table_name.decode('utf-8')
        if isinstance(self.feature, bytes):
            self.feature = self.feature.decode('utf-8')
        
        # Load price data once (GPU tensor)
        self.price_data = self.price_provider.get_price_data(
            self.table_name,
            self.feature,
            self.data_start_index,
            self.data_end_index
        )
    
    @abstractmethod
    def sense(self, t: int, output: torch.Tensor):
        """
        Generate observation at timestep t (all on GPU).
        
        Args:
            t: Current timestep index (0-indexed within price_data)
            output: Pre-allocated output buffer [vl] to write to (in-place)
        """
        pass


# ===================================================================
# Sensor Registry
# ===================================================================

# Registry: sensor_name → FlexibleSensorModule class
FLEXIBLE_SENSOR_REGISTRY: Dict[str, Type[FlexibleSensorModule]] = {}


def register_flexible_sensor(name: str):
    """
    Decorator to register flexible sensor implementation.
    
    Usage:
        @register_flexible_sensor('fx_PLI')
        class FlexiblePLISensor(FlexibleSensorModule):
            ...
    """
    def decorator(cls):
        FLEXIBLE_SENSOR_REGISTRY[name] = cls
        return cls
    return decorator


def get_flexible_sensor_class(name: str) -> Type[FlexibleSensorModule]:
    """
    Look up flexible sensor class by name.
    
    Args:
        name: Sensor name (e.g., 'fx_PLI')
    
    Returns:
        FlexibleSensorModule subclass
    
    Raises:
        KeyError: If sensor not registered
    """
    if name not in FLEXIBLE_SENSOR_REGISTRY:
        raise KeyError(
            f"Unknown flexible sensor type: {name}. "
            f"Available: {list(FLEXIBLE_SENSOR_REGISTRY.keys())}"
        )
    return FLEXIBLE_SENSOR_REGISTRY[name]


# ===================================================================
# Flexible PLI Sensor
# ===================================================================

@register_flexible_sensor('fx_PLI')
class FlexiblePLISensor(FlexibleSensorModule):
    """
    Price List Input: sliding window of recent prices.
    Flexible: Can use any table, feature, and window size.
    
    Parameters:
        [0]: window_size (int) - number of recent prices to include
        [1]: type (str, optional) - 'close', 'open', 'high', 'low' (overrides scape feature)
    
    Configuration (from scape_data):
        - currency_pair: Currency pair table
        - feature: Price feature (if not in parameters)
        - data_start_index: Starting historical index
        - data_end_index: Ending historical index
    """
    
    def __init__(
        self, 
        config: Dict[str, Any], 
        price_provider: PriceDataProvider, 
        scape_data: Any,
        device: str = 'mps'
    ):
        # Window size from parameters
        window_size = config.get('parameters', [])
        if window_size:
            self.window_size = window_size[0]
        else:
            self.window_size = config.get('vl', 20)  # Default to VL if no parameters
        
        # Feature override from parameters (if provided)
        feature_override = None
        if len(config.get('parameters', [])) > 1:
            feature_override = config['parameters'][1]
            if isinstance(feature_override, bytes):
                feature_override = feature_override.decode('utf-8')
        
        # Initialize base class
        super().__init__(config, price_provider, scape_data, device)
        
        # Override feature if specified in parameters
        if feature_override and feature_override in ['close', 'open', 'high', 'low']:
            self.feature = feature_override
            # Reload price data with new feature
            self.price_data = self.price_provider.get_price_data(
                self.table_name,
                self.feature,
                self.data_start_index,
                self.data_end_index
            )
        
        # Validate VL matches window size
        if self.vl != self.window_size:
            raise ValueError(
                f"PLI sensor VL ({self.vl}) must match window_size parameter ({self.window_size})"
            )
    
    def sense(self, t: int, output: torch.Tensor):
        """
        Stub method - not used in fast path.
        SensorBank uses precomputed caches instead.
        """
        raise NotImplementedError(
            "PLI sensor sense() not used in fast path. Use SensorBank with precomputed caches."
        )


# ===================================================================
# Flexible PCI Sensor
# ===================================================================

@register_flexible_sensor('fx_PCI')
class FlexiblePCISensor(FlexibleSensorModule):
    """
    Price Chart Input: 2D heatmap of price history.
    Flexible: Can use any table, feature, and resolution.
    
    Parameters:
        [0]: h_res (int) - horizontal resolution (time bins)
        [1]: v_res (int) - vertical resolution (price bins)
    
    Configuration (from scape_data):
        - currency_pair: Currency pair table
        - feature: Price feature
        - data_start_index: Starting historical index
        - data_end_index: Ending historical index
    """
    
    def __init__(
        self, 
        config: Dict[str, Any], 
        price_provider: PriceDataProvider, 
        scape_data: Any,
        device: str = 'mps'
    ):
        # Initialize base class first
        super().__init__(config, price_provider, scape_data, device)
        
        # Extract parameters
        parameters = config.get('parameters', [])
        if len(parameters) < 2:
            raise ValueError(f"PCI sensor requires [h_res, v_res] parameters, got: {parameters}")
        
        self.h_res = parameters[0]  # horizontal (time)
        self.v_res = parameters[1]  # vertical (price)
        
        # Validate VL matches flattened heatmap size
        expected_vl = self.h_res * self.v_res
        if self.vl != expected_vl:
            raise ValueError(
                f"PCI sensor VL ({self.vl}) must match h_res*v_res ({expected_vl})"
            )
    
    def sense(self, t: int, output: torch.Tensor):
        """
        Stub method - not used in fast path.
        SensorBank uses precomputed caches instead.
        """
        raise NotImplementedError(
            "PCI sensor sense() not used in fast path. Use SensorBank with precomputed caches."
        )


# ===================================================================
# Internal Sensor (Stateful, reads from scape)
# ===================================================================

@register_flexible_sensor('fx_Internals')
class FlexibleInternalSensor(FlexibleSensorModule):
    """
    Internal sensor: reads trading state from scape.
    Provides: [Position, Entry, Previous_PC]
    
    This sensor doesn't use price data, but reads from scape state.
    Configuration from scape_data is still required for initialization.
    """
    
    def __init__(
        self, 
        config: Dict[str, Any], 
        price_provider: PriceDataProvider, 
        scape_data: Any,
        device: str = 'mps'
    ):
        # Initialize base class (but we won't use price_data)
        super().__init__(config, price_provider, scape_data, device)
        
        # Internal sensor VL should be 3
        if self.vl != 3:
            raise ValueError(f"Internal sensor VL must be 3, got {self.vl}")
    
    def sense(self, t: int, output: torch.Tensor):
        """
        Read state from scape (requires scape to be passed separately).
        
        Note: This method signature is for compatibility, but internal sensor
        should use read_state() method that takes scape as parameter.
        """
        raise NotImplementedError(
            "Internal sensor should use read_state(scape) method, not sense(t, output)"
        )
    
    def read_state(self, scape: Any) -> torch.Tensor:
        """
        Read current internal sensor state from scape (GPU tensors).
        
        Args:
            scape: BatchedFXScape instance with current state
        
        Returns:
            [batch_size, 3] tensor: [Position, Entry, Previous_PC]
        """
        batch_size = scape.position.shape[0] if hasattr(scape.position, 'shape') else 1
        output = torch.zeros(batch_size, 3, device=self.device, dtype=torch.float32)
        
        # Copy state directly from scape (all GPU operations, no CPU calls)
        output[:, 0] = scape.position.float()  # Position: -1, 0, or 1
        output[:, 1] = scape.entry_price       # Entry price
        output[:, 2] = scape.prev_pc           # Previous percentage change
        
        return output


# ===================================================================
# Sensor Factory
# ===================================================================

class SensorFactory:
    """
    Factory for creating flexible sensors with shared price provider.
    """
    
    def __init__(self, device: str = 'mps'):
        """
        Initialize sensor factory.
        
        Args:
            device: Target device ('mps', 'cuda', 'cpu')
        """
        self.device = device
        self.price_provider = PriceDataProvider(device=device)
    
    def create_sensor(
        self, 
        config: Dict[str, Any], 
        scape_data: Any
    ) -> FlexibleSensorModule:
        """
        Create sensor from configuration.
        
        Args:
            config: Sensor configuration dict with:
                - name: Sensor name
                - vl: Vector length
                - parameters: Sensor-specific parameters
            scape_data: ScapeConfig or dict with table/feature/window info
        
        Returns:
            Instantiated FlexibleSensorModule
        """
        sensor_name = config['name']
        SensorClass = get_flexible_sensor_class(sensor_name)
        return SensorClass(
            config, 
            price_provider=self.price_provider, 
            scape_data=scape_data,
            device=self.device
        )
    
    def get_price_provider(self) -> PriceDataProvider:
        """Get the shared price provider instance."""
        return self.price_provider


# ===================================================================
# SensorBank: Fast Path with Precomputed Caches
# ===================================================================

class SensorBank:
    """
    Fast-path sensor bank with precomputed PLI/PCI caches.
    Precomputes all timestep outputs once during init, then uses cached copies during execution.
    """
    
    def __init__(
        self,
        sensor_configs: List[Dict[str, Any]],
        prices: torch.Tensor,
        device: str,
        batch_size: int,
        timesteps: int,
        scape_data: Any
    ):
        """
        Initialize sensor bank with precomputed caches.
        
        Args:
            sensor_configs: List of sensor config dicts
            prices: [timesteps] GPU tensor of prices
            device: Target device
            batch_size: Batch size for execution
            timesteps: Number of timesteps
            scape_data: ScapeConfig for sensor initialization
        """
        self.device = device
        self.batch_size = batch_size
        self.timesteps = timesteps
        self.prices = prices
        
        # Build sensors and caches
        factory = SensorFactory(device=device)
        self.sensors = []
        self.cached_sensors = []  # Sensors with precomputed caches
        self.internal_sensor = None
        self.slice_metadata = []  # (start, end) offsets for each sensor
        
        obs_offset = 0
        for sensor_config in sensor_configs:
            sensor = factory.create_sensor(sensor_config, scape_data)
            self.sensors.append(sensor)
            
            if sensor.name == 'fx_Internals':
                # Internal sensor: no cache, reads from scape state
                self.internal_sensor = sensor
                self.slice_metadata.append((obs_offset, obs_offset + sensor.vl))
                obs_offset += sensor.vl
            else:
                # Price-based sensor: build cache
                cache = self._build_sensor_cache(sensor, prices, timesteps)
                self.cached_sensors.append({
                    'sensor': sensor,
                    'cache': cache,  # [timesteps, vl]
                    'start': obs_offset,
                    'end': obs_offset + sensor.vl
                })
                self.slice_metadata.append((obs_offset, obs_offset + sensor.vl))
                obs_offset += sensor.vl
    
    def _build_sensor_cache(self, sensor: FlexibleSensorModule, prices: torch.Tensor, timesteps: int) -> torch.Tensor:
        """
        Build precomputed cache for a price-based sensor.
        
        Returns:
            [timesteps, vl] tensor with all timestep outputs precomputed
        """
        if sensor.name == 'fx_PLI':
            window_size = sensor.window_size
            return self._build_pli_cache(sensor, prices, timesteps, window_size)
        elif sensor.name == 'fx_PCI':
            h_res = sensor.h_res
            v_res = sensor.v_res
            return self._build_pci_cache(sensor, prices, timesteps, h_res, v_res)
        else:
            raise ValueError(f"Unknown cached sensor type: {sensor.name}")
    
    def _build_pli_cache(self, sensor: FlexibleSensorModule, prices: torch.Tensor, timesteps: int, window_size: int) -> torch.Tensor:
        """
        Build PLI cache using unfold for vectorized operations.
        
        Returns:
            [timesteps, vl] tensor with L2-normalized windows
        """
        vl = sensor.vl
        
        # Pad head with first price (matching current behavior)
        padded_prices = torch.cat([prices[0:1].repeat(window_size - 1), prices])
        
        # Use unfold to extract all windows at once: [timesteps, window_size]
        # unfold(dimension, size, step): extracts sliding windows
        if len(padded_prices) < window_size:
            # Edge case: not enough data
            windows = padded_prices.unsqueeze(0).repeat(timesteps, 1)
            if windows.shape[1] < window_size:
                padding = windows[:, 0:1].repeat(1, window_size - windows.shape[1])
                windows = torch.cat([padding, windows], dim=1)
        else:
            # Extract windows using unfold
            windows = padded_prices.unfold(0, window_size, 1)  # [len-window_size+1, window_size]
            
            # Take first timesteps windows (may need to pad if unfold produced fewer)
            if windows.shape[0] < timesteps:
                # Repeat last window
                last_window = windows[-1:].repeat(timesteps - windows.shape[0], 1)
                windows = torch.cat([windows, last_window], dim=0)
            else:
                windows = windows[:timesteps]
        
        # L2 normalize each window (vectorized)
        # Normalizer = sqrt(sum(val^2)) for each window
        norms = torch.sqrt(torch.sum(windows * windows, dim=1, keepdim=True))  # [timesteps, 1]
        # Avoid division by zero
        norms = torch.clamp(norms, min=1e-8)
        normalized = windows / norms  # [timesteps, window_size]
        
        # Ensure contiguous and correct shape
        cache = normalized.contiguous()
        assert cache.shape == (timesteps, vl), f"PLI cache shape mismatch: {cache.shape} != ({timesteps}, {vl})"
        
        return cache
    
    def _build_pci_cache(self, sensor: FlexibleSensorModule, prices: torch.Tensor, timesteps: int, h_res: int, v_res: int) -> torch.Tensor:
        """
        Build PCI cache using unfold for vectorized operations.
        
        Returns:
            [timesteps, vl] tensor with flattened heatmaps
        """
        vl = sensor.vl
        
        # Pad head with first price
        padded_prices = torch.cat([prices[0:1].repeat(h_res - 1), prices])
        
        # Extract windows using unfold: [timesteps, h_res]
        if len(padded_prices) < h_res:
            windows = padded_prices.unsqueeze(0).repeat(timesteps, 1)
            if windows.shape[1] < h_res:
                padding = windows[:, 0:1].repeat(1, h_res - windows.shape[1])
                windows = torch.cat([padding, windows], dim=1)
        else:
            windows = padded_prices.unfold(0, h_res, 1)  # [len-h_res+1, h_res]
            if windows.shape[0] < timesteps:
                last_window = windows[-1:].repeat(timesteps - windows.shape[0], 1)
                windows = torch.cat([windows, last_window], dim=0)
            else:
                windows = windows[:timesteps]
        
        # Normalize each window to [0, 1] (vectorized min/max)
        price_min = windows.min(dim=1, keepdim=True)[0]  # [timesteps, 1]
        price_max = windows.max(dim=1, keepdim=True)[0]  # [timesteps, 1]
        price_range = price_max - price_min
        price_range = torch.clamp(price_range, min=1e-8)
        
        normalized = (windows - price_min) / price_range  # [timesteps, h_res]
        
        # Bin indices: [timesteps, h_res]
        bin_indices = (normalized * (v_res - 1)).long()
        bin_indices = torch.clamp(bin_indices, 0, v_res - 1)
        
        # Create heatmaps using one_hot: [timesteps, h_res, v_res]
        # Use scatter_ or one_hot for vectorized heatmap creation
        heatmaps = torch.zeros(timesteps, h_res, v_res, device=self.device, dtype=torch.float32)
        
        # Vectorized assignment: for each timestep, set heatmap[bin_indices[t, i], i] = 1.0
        time_indices = torch.arange(timesteps, device=self.device).unsqueeze(1).expand(-1, h_res)  # [timesteps, h_res]
        col_indices = torch.arange(h_res, device=self.device).unsqueeze(0).expand(timesteps, -1)  # [timesteps, h_res]
        
        # Scatter: heatmaps[time_indices, col_indices, bin_indices] = 1.0
        heatmaps.scatter_(2, bin_indices.unsqueeze(-1), 1.0)
        
        # Flatten: [timesteps, h_res * v_res]
        cache = heatmaps.reshape(timesteps, vl).contiguous()
        assert cache.shape == (timesteps, vl), f"PCI cache shape mismatch: {cache.shape} != ({timesteps}, {vl})"
        
        return cache
    
    def sense_timestep(self, t: int, obs_buffer: torch.Tensor, scape: Any):
        """
        Fill observation buffer for timestep t using cached data.
        
        Args:
            t: Timestep index (0-indexed)
            obs_buffer: [batch_size, obs_dim] buffer to fill
            scape: BatchedFXScape instance (for internal sensor)
        """
        # Fill cached sensors (PLI, PCI)
        for cached in self.cached_sensors:
            start, end = cached['start'], cached['end']
            cache_t = cached['cache'][t]  # [vl]
            # Broadcast to batch: [batch_size, vl]
            obs_buffer[:, start:end] = cache_t.unsqueeze(0).expand(self.batch_size, -1)
        
        # Fill internal sensor (reads from scape state)
        if self.internal_sensor:
            start, end = self.slice_metadata[-1]  # Internal is last
            internal_output = self.internal_sensor.read_state(scape)  # [batch_size, 3]
            obs_buffer[:, start:end] = internal_output
    
    def get_cache_tensors(self) -> List[torch.Tensor]:
        """
        Get list of cache tensors for scripted access.
        Returns: List of [timesteps, vl] tensors (one per cached sensor)
        """
        return [cached['cache'] for cached in self.cached_sensors]
    
    def get_cache_slices(self) -> List[Tuple[int, int]]:
        """
        Get list of (start, end) slice offsets for cached sensors.
        Returns: List of (start, end) tuples matching cache_tensors order
        """
        return [(cached['start'], cached['end']) for cached in self.cached_sensors]
    
    def get_internal_slice(self) -> Tuple[int, int]:
        """
        Get (start, end) slice offset for internal sensor.
        Returns: (start, end) tuple, or None if no internal sensor
        """
        if self.internal_sensor:
            return self.slice_metadata[-1]
        return None


# ===================================================================
# Utility Functions
# ===================================================================

def list_available_flexible_sensors() -> List[str]:
    """Return list of registered flexible sensor names."""
    return list(FLEXIBLE_SENSOR_REGISTRY.keys())

