#!/usr/bin/env python3
"""
substrate.py - Neural Substrate Forward Pass
"""

from typing import List, Any
import torch


class Substrate:
    """Neural substrate compute kernel for feedforward layers."""
    
    def __init__(
        self, 
        layer_sizes: List[int],
        connections: Any,
        activation: str = 'tanh',
        device: str = 'mps'
    ):
        self.device = device
        self.layer_sizes = layer_sizes
        self.activation = activation
        
        # Note: Weights are built but not stored here in new architecture
        # Weight building is done in executor for batched execution
        # This class is kept for structure/validation only
        self._validate_connections(connections)
    
    def _validate_connections(self, connections: Any):
        """Validate connection structure."""
        if connections.status != 'ready':
            raise ValueError(f"Connections not ready: status={connections.status}")
        
        if not hasattr(connections, 'weight_matrices') or not connections.weight_matrices:
            raise ValueError("ConnectionSpec must have weight_matrices field")
    
