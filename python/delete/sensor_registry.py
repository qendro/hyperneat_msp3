#!/usr/bin/env python3
"""
sensor_registry.py - Sensor Implementations

Purpose: Extensible registry for sensor types (PLI, PCI, technical indicators) with polymorphic interface.

Responsibilities:
- Define abstract SensorModule base class
- Register concrete sensor implementations
- Allocate sensor-specific output buffers
- Generate observations from raw scape data at each timestep
"""

from abc import ABC, abstractmethod
from typing import Dict, Type, Any, List
import torch
import numpy as np


class SensorModule(ABC):
    """Base class for all sensor types"""
    
    def __init__(self, config: Dict[str, Any], device: str = 'mps'):
        """
        Initialize sensor from configuration.
        
        Args:
            config: Sensor configuration dict from spec
            device: Target device ('mps', 'cuda', 'cpu')
        """
        self.config = config
        self.name = config['name']
        self.vl = config['vl']
        self.parameters = config.get('parameters', [])
        self.device = device
    
    @abstractmethod
    def allocate_buffer(self) -> torch.Tensor:
        """
        Allocate appropriately-sized output buffer on device.
        
        Returns:
            Tensor of shape matching sensor VL
        """
        pass
    
    @abstractmethod
    def sense(self, t: int, scape_data: Any, output: torch.Tensor):
        """
        Generate observation at timestep t and write to pre-allocated buffer.
        
        Args:
            t: Current timestep index
            scape_data: Scape data (e.g., ScapeConfig or FXScape instance)
            output: Pre-allocated output buffer to write to (in-place)
        """
        pass


# Registry: sensor_name → SensorModule class
SENSOR_REGISTRY: Dict[str, Type[SensorModule]] = {}


def register_sensor(name: str):
    """
    Decorator to register sensor implementation.
    
    Usage:
        @register_sensor('fx_PLI')
        class PLISensor(SensorModule):
            ...
    """
    def decorator(cls):
        SENSOR_REGISTRY[name] = cls
        return cls
    return decorator


def get_sensor_class(name: str) -> Type[SensorModule]:
    """
    Look up sensor class by name.
    
    Args:
        name: Sensor name (e.g., 'fx_PLI')
    
    Returns:
        SensorModule subclass
    
    Raises:
        KeyError: If sensor not registered
    """
    if name not in SENSOR_REGISTRY:
        raise KeyError(f"Unknown sensor type: {name}. Available: {list(SENSOR_REGISTRY.keys())}")
    return SENSOR_REGISTRY[name]


# ===================================================================
# Concrete Sensor Implementations
# ===================================================================

@register_sensor('fx_PLI')
class PLISensor(SensorModule):
    """
    Price List Input: sliding window of recent prices.
    
    Parameters:
        [0]: window_size (int) - number of recent prices to include
    
    Output:
        [window_size] tensor of recent prices
    
    Example:
        parameters=[20] → returns last 20 prices
    """
    
    def __init__(self, config: Dict[str, Any], device: str = 'mps'):
        super().__init__(config, device)
        self.window_size = self.parameters[0] if self.parameters else 20
        
        # Validate VL matches window size
        if self.vl != self.window_size:
            raise ValueError(
                f"PLI sensor VL ({self.vl}) must match window_size parameter ({self.window_size})"
            )
    
    def allocate_buffer(self) -> torch.Tensor:
        """Allocate [window_size] tensor"""
        return torch.zeros(self.window_size, device=self.device, dtype=torch.float32)
    
    def sense(self, t: int, scape_data: Any, output: torch.Tensor):
        """
        Fill output buffer with sliding window of prices.
        
        For t < window_size, pads with earliest available prices.
        """
        # Get price tensor from scape (ensure it's a torch.Tensor)
        if hasattr(scape_data, 'prices'):
            prices = scape_data.prices  # torch.Tensor on device
            # Ensure it's a tensor (not numpy array)
            if not isinstance(prices, torch.Tensor):
                prices = torch.tensor(prices, device=self.device, dtype=torch.float32)
        else:
            # Fallback: assume scape_data is ScapeConfig
            prices = torch.tensor(scape_data.prices, device=self.device, dtype=torch.float32)
        
        # Compute window bounds
        window_start = max(0, t - self.window_size + 1)
        window_end = t + 1
        
        # Extract window
        window = prices[window_start:window_end]
        
        # Pad if necessary (early timesteps)
        if len(window) < self.window_size:
            pad_size = self.window_size - len(window)
            # Repeat first price to pad (ensure padding is a tensor)
            first_price = prices[0] if isinstance(prices, torch.Tensor) else torch.tensor(prices[0], device=self.device, dtype=torch.float32)
            padding = first_price.repeat(pad_size)
            window = torch.cat([padding, window])
        
        # DIAGNOSTIC: Log sensor window variation (first 5 timesteps and every 100th)
        if t < 5 or t % 100 == 0:
            import logging
            logger = logging.getLogger('gpu_runtime')
            window_min = window.min().item()
            window_max = window.max().item()
            unique_vals = len(torch.unique(window))
            # Use INFO level so it shows up in logs
            logger.info(
                f"PLISensor t={t}: window_start={window_start}, window_end={window_end}, "
                f"window_len={len(window)}, unique_vals={unique_vals}, "
                f"min={window_min:.6f}, max={window_max:.6f}, "
                f"sample={[f'{w.item():.3f}' for w in window[:5]]}, "
                f"actual_prices_sample={[f'{p.item():.3f}' for p in prices[max(0,window_start-2):min(len(prices),window_end+2)]]}"
            )
        
        # Normalize window (matching Erlang sensor.erl normalize/1)
        # Erlang: Normalizer=math:sqrt(lists:sum([Val*Val||Val<-Vector])), [Val/Normalizer || Val <- Vector]
        normalizer = torch.sqrt(torch.sum(window * window))
        if normalizer > 0:
            window = window / normalizer
        
        # Write to output buffer (in-place)
        output[:] = window


@register_sensor('fx_PCI')
class PCISensor(SensorModule):
    """
    Price Chart Input: 2D heatmap of price history.
    
    Parameters:
        [0]: h_res (int) - horizontal resolution (time bins)
        [1]: v_res (int) - vertical resolution (price bins)
    
    Output:
        [h_res * v_res] flattened 2D representation of price history
    
    Example:
        parameters=[10, 8] → 10 time bins, 8 price bins → VL=80
    """
    
    def __init__(self, config: Dict[str, Any], device: str = 'mps'):
        super().__init__(config, device)
        
        if len(self.parameters) < 2:
            raise ValueError(f"PCI sensor requires [h_res, v_res] parameters, got: {self.parameters}")
        
        self.h_res = self.parameters[0]  # horizontal (time)
        self.v_res = self.parameters[1]  # vertical (price)
        
        # Validate VL matches flattened heatmap size
        expected_vl = self.h_res * self.v_res
        if self.vl != expected_vl:
            raise ValueError(
                f"PCI sensor VL ({self.vl}) must match h_res*v_res ({expected_vl})"
            )
    
    def allocate_buffer(self) -> torch.Tensor:
        """Allocate [h_res * v_res] flattened tensor"""
        return torch.zeros(self.vl, device=self.device, dtype=torch.float32)
    
    def sense(self, t: int, scape_data: Any, output: torch.Tensor):
        """
        Generate 2D price chart heatmap.
        
        Strategy:
        1. Extract recent price window (h_res prices)
        2. Normalize prices to [0, 1] range
        3. Bin into v_res vertical bins
        4. Create binary heatmap (1 where price falls in bin)
        5. Flatten and write to output
        """
        # Get price tensor (ensure it's a torch.Tensor)
        if hasattr(scape_data, 'prices'):
            prices = scape_data.prices
            # Ensure it's a tensor (not numpy array)
            if not isinstance(prices, torch.Tensor):
                prices = torch.tensor(prices, device=self.device, dtype=torch.float32)
        else:
            prices = torch.tensor(scape_data.prices, device=self.device, dtype=torch.float32)
        
        # Extract window (last h_res prices up to t)
        window_start = max(0, t - self.h_res + 1)
        window_end = t + 1
        window = prices[window_start:window_end]
        
        # Pad if necessary
        if len(window) < self.h_res:
            pad_size = self.h_res - len(window)
            # Repeat first price to pad (ensure padding is a tensor)
            first_price = prices[0] if isinstance(prices, torch.Tensor) else torch.tensor(prices[0], device=self.device, dtype=torch.float32)
            padding = first_price.repeat(pad_size)
            window = torch.cat([padding, window])
        
        # Normalize to [0, 1] based on window min/max
        price_min = window.min()
        price_max = window.max()
        price_range = price_max - price_min
        
        if price_range > 1e-8:
            normalized = (window - price_min) / price_range
        else:
            # Flat price range - all prices map to middle
            normalized = torch.ones_like(window) * 0.5
        
        # Bin into vertical resolution
        # Each price gets assigned to one of v_res bins
        bin_indices = (normalized * (self.v_res - 1)).long()
        bin_indices = torch.clamp(bin_indices, 0, self.v_res - 1)
        
        # Create 2D heatmap [v_res, h_res] (row=price bin, col=time)
        heatmap = torch.zeros((self.v_res, self.h_res), device=self.device, dtype=torch.float32)
        
        # Set 1.0 where price falls
        for time_idx, bin_idx in enumerate(bin_indices):
            heatmap[bin_idx, time_idx] = 1.0
        
        # Flatten row-major (standard) and write to output
        output[:] = heatmap.flatten()


# ===================================================================
# Factory Function
# ===================================================================

def create_sensor(config: Dict[str, Any], device: str = 'mps') -> SensorModule:
    """
    Factory function to instantiate sensor from config.
    
    Args:
        config: Sensor configuration dict
        device: Target device ('mps', 'cuda', 'cpu')
    
    Returns:
        Instantiated SensorModule
    
    Raises:
        KeyError: If sensor type not registered
    """
    sensor_name = config['name']
    SensorClass = get_sensor_class(sensor_name)
    return SensorClass(config, device=device)


# ===================================================================
# Utility Functions
# ===================================================================

def list_available_sensors() -> List[str]:
    """Return list of registered sensor names"""
    return list(SENSOR_REGISTRY.keys())

