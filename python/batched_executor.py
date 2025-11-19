#!/usr/bin/env python3
"""
batched_executor.py - Unified Batched Agent Executor

Purpose: Execute batches of agents with sequential GPU processing.
All operations on GPU, no CPU calls during timestep execution.

Responsibilities:
- Coordinate sensors, substrate, actuators, and scape
- Process timesteps sequentially but entirely on GPU
- Return fitness results for all agents in batch
"""

import torch
import logging
from typing import List, Dict, Any

from substrate import Substrate
from batched_sensors import SensorFactory, FlexibleSensorModule
from batched_scape import BatchedFXScape
from spec_loader import AgentSpec


class BatchedAgentExecutor:
    """
    Unified batched executor for sequential GPU processing.
    All timesteps processed sequentially, but all operations on GPU.
    """
    
    def __init__(self, agent_specs: List[AgentSpec], device: str = 'mps'):
        """
        Initialize batched executor.
        
        Args:
            agent_specs: List of AgentSpec instances (must share same template)
            device: Target device ('mps', 'cuda', 'cpu')
        """
        self.logger = logging.getLogger('gpu_runtime')
        self.device = device
        self.batch_size = len(agent_specs)
        self.specs = agent_specs
        
        if self.batch_size == 0:
            raise ValueError("BatchedAgentExecutor requires at least one spec")
        
        # Use first spec as template
        template = agent_specs[0]
        
        # Extract configuration
        # Use tuning.max_attempts for number of cycles (from Erlang tuning_duration calculation)
        # This varies based on opmode (gt vs benchmark) and config.erl tuning_duration()
        self.timesteps = template.tuning.max_attempts
        
        # Validate that price data is long enough for the requested timesteps
        price_data_length = len(template.scape_data.prices)
        if price_data_length < self.timesteps:
            raise ValueError(
                f"Insufficient price data: need {self.timesteps} timesteps, "
                f"but only have {price_data_length} prices"
            )
        
        # 1. Build Substrate (shared structure, batched weights)
        self.layer_sizes = self._extract_layer_sizes(template)
        self.substrate = Substrate(
            layer_sizes=self.layer_sizes,
            connections=template.connections,
            activation=template.neurons[0].activation if template.neurons else 'tanh',
            device=device
        )
        
        # Stack weights for batch execution: [batch_size, to_dim, from_dim] per layer
        self.batched_weights = self._stack_weights(agent_specs)
        
        # 2. Build Sensors (using flexible sensor system)
        self.sensor_factory = SensorFactory(device=device)
        self.sensors = []
        for sensor_config in template.sensors:
            sensor_dict = self._sensor_config_to_dict(sensor_config)
            sensor = self.sensor_factory.create_sensor(sensor_dict, template.scape_data)
            self.sensors.append(sensor)
        
        # Separate internal sensor if present
        self.internal_sensor = None
        self.price_sensors = []
        for sensor in self.sensors:
            if sensor.name == 'fx_Internals':
                self.internal_sensor = sensor
            else:
                self.price_sensors.append(sensor)
        
        # 3. Build Batched Scape
        # Get prices from scape_data (already loaded as numpy array)
        prices_tensor = torch.tensor(
            template.scape_data.prices, 
            device=device, 
            dtype=torch.float32
        )
        self.scape = BatchedFXScape(
            batch_size=self.batch_size,
            timesteps=self.timesteps,
            prices=prices_tensor,
            device=device
        )
        
        # 4. Pre-allocate buffers
        self._allocate_buffers()
    
    def _extract_layer_sizes(self, spec: AgentSpec) -> List[int]:
        """Extract layer sizes from spec."""
        if hasattr(spec.connections, 'layer_sizes') and spec.connections.layer_sizes:
            return spec.connections.layer_sizes
        
        # Fallback: sum sensor/actuator VLs
        sensor_vl = sum(s.vl for s in spec.sensors)
        actuator_vl = sum(a.vl for a in spec.actuators)
        return [sensor_vl, actuator_vl]
    
    def _sensor_config_to_dict(self, sensor_config: Any) -> Dict[str, Any]:
        """Convert SensorConfig to dict for sensor factory."""
        return {
            'name': sensor_config.name,
            'vl': sensor_config.vl,
            'parameters': sensor_config.parameters,
            'id': sensor_config.id,
            'type': sensor_config.type,
            'scape': sensor_config.scape,
            'fanout_ids': getattr(sensor_config, 'fanout_ids', [])
        }
    
    def _stack_weights(self, specs: List[AgentSpec]) -> List[torch.Tensor]:
        """
        Stack weight matrices from all specs into [batch_size, to_dim, from_dim] tensors.
        """
        num_layers = len(specs[0].connections.weight_matrices)
        batched_layers = []
        
        for layer_idx in range(num_layers):
            layer_matrices = []
            for spec in specs:
                wm = spec.connections.weight_matrices[layer_idx]
                weights = wm['weights']
                to_dim = wm['to_dim']
                from_dim = wm['from_dim']
                
                # Convert to tensor and reshape
                w_tensor = torch.tensor(weights, device=self.device, dtype=torch.float32)
                w_matrix = w_tensor.reshape(from_dim, to_dim).T  # [to_dim, from_dim]
                layer_matrices.append(w_matrix)
            
            # Stack: [batch_size, to_dim, from_dim]
            batched_layers.append(torch.stack(layer_matrices))
        
        return batched_layers
    
    def _allocate_buffers(self):
        """Pre-allocate observation and action buffers."""
        # Observation dimension: sum of all sensor VLs
        obs_dim = sum(s.vl for s in self.sensors)
        
        # Observation buffer: [batch_size, obs_dim]
        self.obs_buffer = torch.zeros(
            self.batch_size, obs_dim,
            device=self.device, dtype=torch.float32
        )
        
        # Action buffer: [batch_size, action_dim]
        # Action dim = sum of actuator VLs (typically 1 for fx_Trade)
        action_dim = sum(a.vl for a in self.specs[0].actuators)
        self.action_buffer = torch.zeros(
            self.batch_size, action_dim,
            device=self.device, dtype=torch.float32
        )
    
    def execute_episode(self) -> List[Dict[str, Any]]:
        """
        Execute full episode for all agents in batch.
        Sequential timestep processing, all on GPU.
        
        Returns:
            List of result dicts [{agent_id, fitness, cycles, goal}]
        """
        # Reset scape state
        self.scape.reset()
        
        # Sequential timestep processing (all on GPU)
        for t in range(self.timesteps):
            # 1. SENSE: Generate observations for all agents
            self._sense_timestep(t)
            
            # 2. FORWARD: Substrate forward pass (batched)
            self._forward_timestep()
            
            # 3. ACT & STEP: Update scape state (batched)
            self._act_and_step_timestep(t)
        
        # 4. EXTRACT FITNESS: Get fitness for all agents
        fitness_tensor = self.scape.get_fitness()  # [batch_size] on GPU
        
        # Convert to results (CPU transfer only at end)
        results = []
        for i, spec in enumerate(self.specs):
            fitness = fitness_tensor[i].item()  # CPU call only at end
            results.append({
                'agent_id': spec.agent_id,
                'fitness': fitness,
                'cycles': self.timesteps,
                'goal': False  # Placeholder
            })
        
        return results
    
    def _sense_timestep(self, t: int):
        """
        Generate observations for all agents at timestep t (all on GPU).
        
        Args:
            t: Current timestep
        """
        obs_offset = 0
        
        # Process price sensors (PLI, PCI, etc.)
        for sensor in self.price_sensors:
            sensor_vl = sensor.vl
            sensor_output = self.obs_buffer[:, obs_offset:obs_offset + sensor_vl]
            
            # Generate observation for all agents in batch
            # Since price sensors are stateless and use same price data,
            # we can compute once and broadcast, or compute per agent if needed
            # For now, compute for first agent and broadcast (optimization)
            single_output = torch.zeros(sensor_vl, device=self.device, dtype=torch.float32)
            sensor.sense(t, single_output)
            
            # Broadcast to all agents (they share same price data)
            sensor_output[:] = single_output.unsqueeze(0).expand(self.batch_size, -1)
            
            obs_offset += sensor_vl
        
        # Process internal sensor (reads from scape state)
        if self.internal_sensor:
            internal_output = self.internal_sensor.read_state(self.scape)  # [batch_size, 3]
            internal_vl = self.internal_sensor.vl
            self.obs_buffer[:, obs_offset:obs_offset + internal_vl] = internal_output
            obs_offset += internal_vl
    
    def _forward_timestep(self):
        """
        Substrate forward pass for all agents (batched, all on GPU).
        """
        # Forward through layers using batched matrix multiplication
        activation = self.obs_buffer  # [batch_size, obs_dim]
        
        for layer_idx, weights in enumerate(self.batched_weights):
            # weights: [batch_size, to_dim, from_dim]
            # activation: [batch_size, from_dim]
            
            # Batched matrix multiply
            activation = torch.bmm(
                weights,  # [batch_size, to_dim, from_dim]
                activation.unsqueeze(-1)  # [batch_size, from_dim, 1]
            ).squeeze(-1)  # [batch_size, to_dim]
            
            # Apply activation (tanh)
            activation = torch.tanh(activation)
        
        # Store actions
        self.action_buffer[:] = activation
    
    def _act_and_step_timestep(self, t: int):
        """
        Process actions and update scape state (batched, all on GPU).
        
        Args:
            t: Current timestep
        """
        # Extract action signal (first dimension, typically single scalar)
        actions = self.action_buffer[:, 0]  # [batch_size]
        
        # Step scape (all on GPU)
        self.scape.step_batch(actions, t)

