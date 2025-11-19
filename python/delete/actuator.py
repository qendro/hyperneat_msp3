#!/usr/bin/env python3
"""
actuator.py - Trading Signal Generation

Purpose: Convert substrate output to concrete trading actions.

Responsibilities:
- Transform substrate output (continuous values) to discrete/continuous actions
- Apply any output transformations (sigmoid, softmax, thresholding)
- Provide stable output buffer for scape consumption
"""

from typing import Dict, Any
import torch


class Actuator:
    """
    Converts substrate output to trading signal.
    
    For Phase 1A: Single scalar output representing trade decision.
    """
    
    def __init__(self, config: Dict[str, Any], device: str = 'mps'):
        """
        Initialize actuator from configuration.
        
        Args:
            config: Actuator configuration dict from spec
            device: Target device ('mps', 'cuda', 'cpu')
        """
        self.config = config
        self.name = config['name']
        self.vl = config['vl']
        self.parameters = config.get('parameters', [])
        self.device = device
        
        # Pre-allocate output buffer (stable address for CUDA graphs)
        self.output_buffer = torch.zeros(self.vl, device=self.device, dtype=torch.float32)
    
    def act(self, substrate_output: torch.Tensor):
        """
        Transform substrate output to action.
        
        Args:
            substrate_output: [output_dim] from substrate forward pass
        
        Side effects:
            Writes to self.output_buffer (in-place)
        """
        if self.name == 'fx_Trade':
            self._fx_trade_action(substrate_output)
        else:
            # Generic passthrough with tanh
            self._generic_action(substrate_output)
    
    def _fx_trade_action(self, substrate_output: torch.Tensor):
        """
        FX trading actuator: binary trade signal.
        
        In Erlang, the substrate/neuron path already applies tanh, and the fx_Trade
        actuator consumes that bounded signal directly. To mirror that behavior on
        GPU, we assume the substrate output is already in roughly [-1, 1] and just
        clamp it for safety instead of applying an additional tanh here.
        
        Output interpretation (unchanged):
            > 0.5:  Buy signal (go long)
            < -0.5: Sell signal (close position)
            else:   Hold (no action)
        
        Args:
            substrate_output: Substrate output tensor
        """
        # Extract first output dimension
        raw_signal = substrate_output[0] if len(substrate_output) > 0 else substrate_output
        
        # Clamp to [-1, 1] but do NOT apply another tanh – substrate already does that.
        signal = torch.clamp(raw_signal, min=-1.0, max=1.0)
        
        # Write to output buffer
        self.output_buffer[0] = signal
    
    def _generic_action(self, substrate_output: torch.Tensor):
        """
        Generic actuator: passthrough with tanh activation.
        
        Args:
            substrate_output: Substrate output tensor
        """
        # Ensure output matches VL
        if len(substrate_output) >= self.vl:
            self.output_buffer[:] = torch.tanh(substrate_output[:self.vl])
        else:
            # Pad if substrate output is shorter
            self.output_buffer[:len(substrate_output)] = torch.tanh(substrate_output)
            self.output_buffer[len(substrate_output):] = 0.0
    
    def get_action(self) -> torch.Tensor:
        """
        Return current action buffer (read-only view).
        
        Returns:
            Action tensor [vl]
        """
        return self.output_buffer
    
    def get_action_scalar(self) -> float:
        """
        Get scalar action value (for single-output actuators).
        
        Returns:
            Float value of first action dimension
        """
        return self.output_buffer[0].item()
    
    def reset(self):
        """Reset output buffer to zero"""
        self.output_buffer.zero_()


# ===================================================================
# Factory Function
# ===================================================================

def create_actuator(config: Dict[str, Any], device: str = 'mps') -> Actuator:
    """
    Factory function to instantiate actuator from config.
    
    Args:
        config: Actuator configuration dict
        device: Target device ('mps', 'cuda', 'cpu')
    
    Returns:
        Instantiated Actuator
    """
    return Actuator(config, device=device)

