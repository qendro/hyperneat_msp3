#!/usr/bin/env python3
"""
tensor_agent.py - Unified Tensor-Based Agent Executor

Purpose: Execute agent episodes on GPU using batched tensor operations.
Refactor: Replaces FusedAgent and BatchedFusedAgent.
"""

import torch
import logging
from typing import List, Any, Dict

from substrate import Substrate
from sensor_registry import create_sensor
from actuator import create_actuator
from scape import create_scape

class TensorAgent:
    """
    Executes a batch of agents sharing the same topology (template).
    All operations are vectorized: [Batch, Time, Dim].
    """
    
    def __init__(self, specs: List[Any], device: str = 'mps'):
        self.logger = logging.getLogger('gpu_runtime')
        self.specs = specs
        self.device = device
        self.batch_size = len(specs)
        
        if self.batch_size == 0:
            raise ValueError("TensorAgent requires at least one spec")
            
        # Use first spec as template for structure
        template = specs[0]
        self.template = template
        
        # 1. Build Substrate (Shared Structure, Batched Weights)
        self.layer_sizes = self._extract_layer_sizes(template)
        self.substrate = Substrate(
            layer_sizes=self.layer_sizes,
            connections=template.connections, # Template connections define structure
            activation=template.neurons[0].activation if template.neurons else 'tanh',
            device=device
        )
        
        # Stack weights for batch execution
        self.batched_weights = self._stack_weights(specs)
        
        # 2. Build Sensors (Shared Config)
        self.sensors = [create_sensor(self._to_dict(s), device=device) for s in template.sensors]
        
        # 3. Build Actuators (Shared Config)
        self.actuators = [create_actuator(self._to_dict(a), device=device) for a in template.actuators]
        
        # 4. Build Scape (Shared Environment Config)
        # Note: In Phase 1, all agents in a batch typically run in the same scape configuration
        # (same price history), but we might want independent state tracking.
        # The Scape class currently handles single-agent state.
        # For true batching, we need a BatchedScape or we iterate.
        # For this refactor, we will use the existing Scape but manage state per agent if needed.
        # However, `scape.py` seems designed for single agent. 
        # To support batching without rewriting Scape entirely, we'll use a list of Scapes
        # or modify Scape to be batched.
        # Given the constraint of "Simplifying", we will create a list of Scapes for now,
        # as rewriting Scape to be fully tensor-batched is a larger task (Phase 2/3).
        # BUT: The previous `BatchedFusedAgent` shared one `self.scape` but computed fitness iteratively.
        # Let's look at `BatchedFusedAgent._compute_fitness` in `gpu_runtime.py`.
        # It created a NEW `FXScape` for EACH agent during fitness computation.
        # We will follow that pattern for correctness: Shared data, independent state.
        self.scape_config = template.scape_data
        
        # Pre-allocate buffers
        self._allocate_buffers()
        
    def _extract_layer_sizes(self, spec: Any) -> List[int]:
        """Extract layer sizes from spec."""
        if hasattr(spec.connections, 'layer_sizes') and spec.connections.layer_sizes:
            return spec.connections.layer_sizes
            
        # Fallback
        sensor_vl = sum(s.vl for s in spec.sensors)
        actuator_vl = sum(a.vl for a in spec.actuators)
        return [sensor_vl, actuator_vl]

    def _to_dict(self, obj: Any) -> dict:
        """Helper to convert dataclass to dict."""
        if hasattr(obj, '__dict__'):
            return {
                'name': obj.name,
                'vl': obj.vl,
                'parameters': obj.parameters,
                'id': obj.id,
                'type': obj.type,
                'scape': obj.scape,
                'fanout_ids': getattr(obj, 'fanout_ids', []),
                'fanin_ids': getattr(obj, 'fanin_ids', [])
            }
        return obj

    def _stack_weights(self, specs: List[Any]) -> List[torch.Tensor]:
        """
        Stack weight matrices from all specs into [Batch, To, From] tensors.
        """
        # Collect all weights
        # Structure: [Layer][Agent] -> Matrix
        num_layers = len(specs[0].connections.weight_matrices)
        batched_layers = []
        
        for layer_idx in range(num_layers):
            layer_matrices = []
            for spec in specs:
                # Get weight matrix for this layer
                wm = spec.connections.weight_matrices[layer_idx]
                weights = wm['weights']
                to_dim = wm['to_dim']
                from_dim = wm['from_dim']
                
                # Convert to tensor
                w_tensor = torch.tensor(weights, device=self.device, dtype=torch.float32)
                # Reshape to [To, From] (Transpose of Erlang's [From, To])
                w_matrix = w_tensor.reshape(from_dim, to_dim).T
                layer_matrices.append(w_matrix)
                
            # Stack: [Batch, To, From]
            batched_layers.append(torch.stack(layer_matrices))
            
        return batched_layers

    def _allocate_buffers(self):
        """Pre-allocate IO buffers."""
        self.timesteps = self.scape_config.timesteps
        
        # Observation Buffer: [Batch, Time, ObsDim]
        obs_dim = sum(s.vl for s in self.sensors)
        self.obs_buffer = torch.zeros(
            self.batch_size, self.timesteps, obs_dim, 
            device=self.device, dtype=torch.float32
        )
        
        # Action Buffer (Output of Substrate): [Batch, Time, ActDim]
        # Note: Substrate output is actions
        # We don't strictly need a separate action buffer if substrate returns it,
        # but it's good for inspection.
        
    def execute_episode(self) -> List[Dict]:
        """
        Execute full episode for all agents in batch.
        
        Returns:
            List of result dicts [{agent_id, fitness, ...}]
        """
        # 1. SENSE (Batched)
        # We generate observations for ALL timesteps at once if possible,
        # or timestep by timestep.
        # Since Scape data (prices) is static and shared, we can pre-calculate
        # observations for the whole batch (they are identical if sensors are identical).
        # Optimization: Calculate obs once, expand to batch size.
        
        # Temp buffer for single agent observations: [Time, ObsDim]
        obs_dim = self.obs_buffer.shape[2]
        single_obs = torch.zeros(self.timesteps, obs_dim, device=self.device)
        
        # Run sensors for one agent (since they share config/scape)
        # Note: If sensors had internal state that diverged, this wouldn't work.
        # But PLI/PCI are stateless functions of Scape Data.
        offset = 0
        for sensor in self.sensors:
            # We need a way to "sense all timesteps".
            # Existing sensors implement `sense(t, ...)`
            # We'll loop t here for the single observation generation.
            
            # Create a view into the single_obs buffer for this sensor
            # [Time, SensorVL]
            sensor_vl = sensor.vl
            sensor_slice = single_obs[:, offset:offset+sensor_vl]
            
            # Loop timesteps
            for t in range(self.timesteps):
                # sensor.sense writes to a 1D tensor [VL]
                # We pass a slice of our buffer
                sensor.sense(t, self.scape_config, sensor_slice[t])
                
            offset += sensor_vl
            
        # Expand to batch: [Batch, Time, ObsDim]
        self.obs_buffer = single_obs.unsqueeze(0).expand(self.batch_size, -1, -1)
        
        # 2. FORWARD (Batched)
        # Substrate supports forward_batch: [Batch, Time, Obs] -> [Batch, Time, Act]
        actions = self.substrate.forward_batch(self.obs_buffer, self.batched_weights)
        # actions: [Batch, Time, ActDim]
        
        # 3. ACT & STEP (Per Agent)
        # Since FXScape maintains state (balance, position), and actions differ per agent,
        # we must run the environment step logic per agent.
        # Future Optimization: BatchedScape to run this in parallel tensors.
        
        results = []
        
        # Iterate agents
        for i in range(self.batch_size):
            spec = self.specs[i]
            agent_actions = actions[i] # [Time, ActDim]
            
            # Create fresh Scape for this agent
            # We use the factory to ensure correct type
            scape = create_scape(self.scape_config, device=self.device)
            
            # Run episode step-by-step
            # Note: We have all actions pre-calculated!
            # We just need to feed them to the scape to update state and get fitness.
            
            for t in range(self.timesteps):
                # Get action for this timestep
                # Assuming single actuator for FX Trade
                # If multiple, we'd need to split.
                # For now, take first dim or scalar
                action_val = agent_actions[t, 0].item()
                
                # Step environment
                scape.step(action_val, t)
                
            # Collect fitness
            fitness = scape.get_fitness()
            
            results.append({
                'agent_id': spec.agent_id,
                'fitness': fitness,
                'cycles': self.timesteps,
                'goal': False # Placeholder
            })
            
        return results
