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
        Fill output buffer with sliding window of prices (all on GPU).
        """
        # Compute window bounds
        window_start = max(0, t - self.window_size + 1)
        window_end = t + 1
        
        # Extract window (GPU operation, no CPU calls)
        window = self.price_data[window_start:window_end]
        
        # Pad if necessary (early timesteps)
        if len(window) < self.window_size:
            pad_size = self.window_size - len(window)
            first_price = self.price_data[0]
            padding = first_price.repeat(pad_size)
            window = torch.cat([padding, window])
        
        # Normalize window (matching Erlang sensor.erl normalize/1)
        # Erlang: Normalizer=math:sqrt(lists:sum([Val*Val||Val<-Vector])), [Val/Normalizer || Val <- Vector]
        # All GPU operations
        normalizer = torch.sqrt(torch.sum(window * window))
        if normalizer > 0:
            window = window / normalizer
        
        # Write to output buffer (in-place, GPU operation)
        output[:] = window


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
        Generate 2D price chart heatmap (all on GPU).
        """
        # Extract window (last h_res prices up to t)
        window_start = max(0, t - self.h_res + 1)
        window_end = t + 1
        window = self.price_data[window_start:window_end]
        
        # Pad if necessary
        if len(window) < self.h_res:
            pad_size = self.h_res - len(window)
            first_price = self.price_data[0]
            padding = first_price.repeat(pad_size)
            window = torch.cat([padding, window])
        
        # Normalize to [0, 1] based on window min/max (GPU operations)
        price_min = window.min()
        price_max = window.max()
        price_range = price_max - price_min
        
        if price_range > 1e-8:
            normalized = (window - price_min) / price_range
        else:
            # Flat price range - all prices map to middle
            normalized = torch.ones_like(window) * 0.5
        
        # Bin into vertical resolution (GPU operations)
        bin_indices = (normalized * (self.v_res - 1)).long()
        bin_indices = torch.clamp(bin_indices, 0, self.v_res - 1)
        
        # Create 2D heatmap [v_res, h_res] (GPU operation)
        heatmap = torch.zeros((self.v_res, self.h_res), device=self.device, dtype=torch.float32)
        
        # Set 1.0 where price falls (vectorized GPU operation)
        time_indices = torch.arange(self.h_res, device=self.device)
        heatmap[bin_indices, time_indices] = 1.0
        
        # Flatten and write to output (GPU operation)
        output[:] = heatmap.flatten()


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
# Utility Functions
# ===================================================================

def list_available_flexible_sensors() -> List[str]:
    """Return list of registered flexible sensor names."""
    return list(FLEXIBLE_SENSOR_REGISTRY.keys())

