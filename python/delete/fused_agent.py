#!/usr/bin/env python3
"""
fused_agent.py - Fused Agent Kernel Orchestrator

Purpose:
- Compose agent from spec (sensors, substrate, actuators, scape)
- Orchestrate timestep execution (sense → forward → act → step)
- Pre-allocate all buffers for MPS/CUDA compatibility
- Future: Single fused kernel execution (Phase 3)

Responsibilities:
- Parse spec and extract layer structures (Phase 1B logic)
- Create components with explicit parameters
- Manage buffer lifecycle (owned by FusedAgent)
- Execute timestep loop

Phase 1: Sequential GPU operations with pre-allocated buffers (MPS)
Phase 2: CUDA backend support
Phase 3: True fusion via CUDA graphs / JIT compilation
"""

from typing import Any, List, Optional
import torch

from sensor_registry import create_sensor
from substrate import Substrate
from actuator import create_actuator
from scape import create_scape


class FusedAgent:
    """
    Complete agent executor with fused timestep kernel.
    
    Buffers are owned by FusedAgent (not separate BufferManager).
    Supports multiple sensors (concatenated into obs_buffer).
    """
    
    def __init__(self, spec: Any, device: str = 'mps'):
        """
        Build agent from spec.
        
        Args:
            spec: AgentSpec from Erlang (decoded ETF)
            device: Target device ('mps', 'cuda', 'cpu')
        """
        self.spec = spec
        self.device = device
        
        # Extract layer structure (Phase 1B logic here)
        self.layer_sizes = self._extract_layer_sizes(spec)
        
        # Create components
        self._build_sensors(spec.sensors)
        self._build_substrate(spec)
        self._build_actuators(spec.actuators)
        self._build_scape(spec.scape_data)
        
        # Pre-allocate buffers (owned by FusedAgent)
        self._allocate_buffers()
        
        # Metadata
        self.max_timesteps = self._compute_max_timesteps(spec)
        
        # Debug: Log actual layer sizes for verification
        import logging
        logger = logging.getLogger(__name__)
        logger.info(
            f"FusedAgent created: layer_sizes={self.layer_sizes}, "
            f"sensor_vl={sum(s.vl for s in self.sensors)}, "
            f"actuator_vl={sum(a.vl for a in self.actuators)}, "
            f"obs_buffer_size={self.obs_buffer.shape[0]}, "
            f"action_buffer_size={self.action_buffer.shape[0]}, "
            f"substrate_input={self.substrate.layer_sizes[0] if self.substrate.layer_sizes else 'N/A'}"
        )
    
    # ================================================================
    # COMPOSITION (Build-time)
    # ================================================================
    
    def _extract_layer_sizes(self, spec: Any) -> List[int]:
        """
        Extract actual layer sizes from spec.
        
        Uses layer_sizes from Erlang (optimal format - just neurode counts).
        Erlang's create_substrate returns [Substrate_I, ...hidden..., Substrate_O],
        so layer_sizes already includes input and output layers.
        
        Returns:
            List of neurode counts per layer [input=sensor_vl, hidden..., output=actuator_vl]
        
        Raises:
            ValueError: If layer_sizes is missing or invalid
        """
        # Require layer_sizes from Erlang (new optimal format)
        if not hasattr(spec.connections, 'layer_sizes') or not spec.connections.layer_sizes:
            raise ValueError(
                f"Missing layer_sizes in spec.connections. "
                f"Required for GPU execution. Check Erlang harvest logic."
            )
        
        layer_sizes = spec.connections.layer_sizes
        
        # Get sensor and actuator VLs for verification
        sensor_vl = sum(s.vl for s in spec.sensors)
        actuator_vl = sum(a.vl for a in spec.actuators)
        
        # Validate that layer_sizes matches sensor/actuator VLs
        if len(layer_sizes) == 0:
            # Fallback: direct connection
            return [sensor_vl, actuator_vl]
        elif layer_sizes[0] == sensor_vl and layer_sizes[-1] == actuator_vl:
            # Erlang already included input/output - use as-is
            return layer_sizes
        else:
            # Log warning but use what we have (Erlang should have included input/output)
            import logging
            logger = logging.getLogger('gpu_runtime')
            logger.warning(
                f"Layer sizes mismatch: first={layer_sizes[0]} (expected sensor_vl={sensor_vl}), "
                f"last={layer_sizes[-1]} (expected actuator_vl={actuator_vl}). Using as-is."
            )
            return layer_sizes
    
    def _build_sensors(self, sensor_configs: List[Any]):
        """Create sensor modules from configs"""
        self.sensors = []
        for config in sensor_configs:
            # Convert dataclass to dict if needed
            if hasattr(config, '__dict__'):
                sensor_dict = {
                    'name': config.name,
                    'vl': config.vl,
                    'parameters': config.parameters,
                    'id': config.id,
                    'type': config.type,
                    'scape': config.scape,
                    'fanout_ids': config.fanout_ids
                }
            else:
                sensor_dict = config
            
            self.sensors.append(create_sensor(sensor_dict, device=self.device))
    
    def _build_substrate(self, spec: Any):
        """
        Create pure substrate with explicit layer sizes.
        
        Require neurons to be present with activation function.
        No fallback - let it fail if neurons missing or empty.
        """
        # Require neurons to be present (CPP/CEP neurons for substrate)
        if not spec.neurons or len(spec.neurons) == 0:
            raise ValueError(
                f"Missing neurons in spec. Required for substrate agents. "
                f"Substrate agents must have CPP/CEP neurons with activation functions."
            )
        
        # Extract activation function from first neuron
        # All neurons in substrate agents should use the same activation function
        activation = spec.neurons[0].activation
        if not activation:
            raise ValueError(
                f"Missing activation function in neuron {spec.neurons[0].id}. "
                f"Required for substrate computation."
            )
        
        self.substrate = Substrate(
            layer_sizes=self.layer_sizes,
            connections=spec.connections,
            activation=activation,
            device=self.device
        )
        
        # DIAGNOSTIC: Log substrate weight statistics after loading
        import logging
        logger = logging.getLogger('gpu_runtime')
        
        total_weights = 0
        total_non_zero = 0
        all_min_vals = []
        all_max_vals = []
        
        for layer_idx, W in enumerate(self.substrate.weights):
            non_zero = (W != 0.0).sum().item()
            total = W.nelement()
            min_val = W.min().item()
            max_val = W.max().item()
            
            total_weights += total
            total_non_zero += non_zero
            all_min_vals.append(min_val)
            all_max_vals.append(max_val)
            
            logger.info(
                f"Substrate layer {layer_idx}→{layer_idx+1}: "
                f"shape={W.shape}, non_zero={non_zero}/{total}, "
                f"min={min_val:.6f}, max={max_val:.6f}"
            )
        
        logger.info(
            f"Substrate total weights: non_zero={total_non_zero}/{total_weights}, "
            f"overall_min={min(all_min_vals):.6f}, overall_max={max(all_max_vals):.6f}"
        )
        
        if total_non_zero == 0:
            logger.warning(
                f"⚠ SUBSTRATE WEIGHTS ARE ALL ZERO after loading! "
                f"This will cause zero output. "
                f"Weights may be zero from Erlang or coordinate mapping is wrong."
            )
    
    def _build_actuators(self, actuator_configs: List[Any]):
        """Create actuator modules from configs"""
        self.actuators = []
        for config in actuator_configs:
            # Convert dataclass to dict if needed
            if hasattr(config, '__dict__'):
                actuator_dict = {
                    'name': config.name,
                    'vl': config.vl,
                    'parameters': config.parameters,
                    'id': config.id,
                    'type': config.type,
                    'scape': config.scape,
                    'fanin_ids': config.fanin_ids
                }
            else:
                actuator_dict = config
            
            self.actuators.append(create_actuator(actuator_dict, device=self.device))
    
    def _build_scape(self, scape_data: Any):
        """Create environment/scape"""
        self.scape = create_scape(scape_data, device=self.device)
    
    def _allocate_buffers(self):
        """
        Pre-allocate all buffers for stable GPU addresses.
        Buffers owned by FusedAgent (not separate BufferManager).
        Critical for future CUDA graph capture (Phase 3).
        """
        # Sensor output buffer (aggregated - concatenate all sensor outputs)
        total_sensor_vl = sum(s.vl for s in self.sensors)
        self.obs_buffer = torch.zeros(
            total_sensor_vl, 
            device=self.device, 
            dtype=torch.float32
        )
        
        # Action buffer (aggregated actuator input)
        total_actuator_vl = sum(a.vl for a in self.actuators)
        self.action_buffer = torch.zeros(
            total_actuator_vl,
            device=self.device,
            dtype=torch.float32
        )
        
        # Substrate already allocates layer_activations internally
    
    def _compute_max_timesteps(self, spec: Any) -> int:
        """
        Extract max timesteps from scape config.
        
        Require scape_data.timesteps from Erlang.
        No fallback - let it fail if timesteps missing.
        
        Returns:
            Number of timesteps for episode execution
        
        Raises:
            ValueError: If timesteps is missing or invalid
        """
        if not hasattr(spec.scape_data, 'timesteps'):
            raise ValueError(
                f"Missing timesteps in spec.scape_data. "
                f"Required for GPU execution. Check Erlang scape_data construction."
            )
        
        timesteps = spec.scape_data.timesteps
        if not isinstance(timesteps, int) or timesteps <= 0:
            raise ValueError(
                f"Invalid timesteps value: {timesteps}. "
                f"Must be a positive integer."
            )
        
        return timesteps
    
    # ================================================================
    # EXECUTION (Run-time) - FUSION TARGET (Phase 3)
    # ================================================================
    
    def execute_episode(self) -> float:
        """
        Execute full episode and return fitness.
        
        FUSION TARGET: In Phase 3, this becomes single CUDA kernel.
        Phase 1: Sequential MPS operations
        Phase 2: CUDA backend
        Phase 3: CUDA graph fusion
        
        Returns:
            Final fitness value
        """
        # Reset state
        self.substrate.reset()
        self.scape.reset()
        for actuator in self.actuators:
            actuator.reset()
        
        # Timestep loop
        action_stats = {'min': float('inf'), 'max': float('-inf'), 'trades': 0, 'buy_signals': 0, 'sell_signals': 0, 'actual_trades': 0}
        substrate_outputs = []
        entry_price_before_trade = None
        
        for t in range(self.max_timesteps):
            # Track entry price before trade
            entry_before = self.scape.entry_price.item()
            
            self._execute_timestep(t)
            
            # Track substrate output variation AFTER forward pass
            if t < 5 or t % 100 == 0:  # Log first 5 and every 100th
                substrate_output = self.substrate.layer_activations[-1].clone()
                substrate_output_val = substrate_output.item()
                substrate_outputs.append((t, substrate_output_val))
                
                # DEBUG_DELETE: temporary diagnostic to log substrate output at key timesteps
                import logging
                logger = logging.getLogger('gpu_runtime')
                # Also log what the action_buffer contains (after actuator tanh)
                action_val = self.actuators[0].get_action_scalar() if len(self.actuators) > 0 else 0.0
                logger.info(
                    f"Substrate output t={t}: raw_output={substrate_output_val:.6f}, "
                    f"action_after_tanh={action_val:.6f}, "
                    f"obs_buffer_range=[{self.obs_buffer.min().item():.6f}, {self.obs_buffer.max().item():.6f}]"
                )
            
            # Track action statistics (debug)
            if len(self.actuators) > 0:
                action_val = self.actuators[0].get_action_scalar()
                action_stats['min'] = min(action_stats['min'], action_val)
                action_stats['max'] = max(action_stats['max'], action_val)

                # DEBUG_DELETE: log per-timestep trade signal for Erlang↔GPU parity comparison
                import logging
                logger = logging.getLogger('gpu_runtime')
                logger.info(f"DEBUG_DELETE GPU_FX_TRADE t={t} signal={action_val:.6f}")
                
                # Count buy/sell signals
                if action_val > 0.5:
                    action_stats['buy_signals'] += 1
                elif action_val < -0.5:
                    action_stats['sell_signals'] += 1
                
                # Count actual position entries/exits (trades)
                entry_after = self.scape.entry_price.item()
                if entry_before == 0.0 and entry_after > 0.0:
                    # Entered position
                    action_stats['actual_trades'] += 1
                    entry_price_before_trade = entry_after
                elif entry_before > 0.0 and entry_after == 0.0:
                    # Exited position
                    action_stats['actual_trades'] += 1
                    entry_price_before_trade = None
        
        # Phase 2: Device synchronization (MPS/CUDA/CPU)
        self._synchronize_device()
        
        # Extract fitness
        # NOTE: get_fitness() returns balance + unrealized_pnl (total account value)
        # This matches Erlang: Total_Profit = A#account.balance + A#account.unrealized_PL
        total_fitness = self.scape.get_fitness()
        unrealized_pnl = self.scape.get_unrealized_pnl()
        in_position = self.scape.is_in_position()
        
        # Store action stats for debugging (accessible via get_summary)
        self._last_action_stats = action_stats
        
        # DIAGNOSTIC: Log detailed episode statistics
        import logging
        logger = logging.getLogger('gpu_runtime')
        
        # Log substrate output variation
        if substrate_outputs:
            output_vals = [out for _, out in substrate_outputs]
            output_variation = max(output_vals) - min(output_vals) if len(output_vals) > 1 else 0.0
            logger.info(
                f"Episode diagnostic: "
                f"substrate_output_variation={output_variation:.6f} "
                f"(sample: {[f'{o:.3f}' for _, o in substrate_outputs[:5]]}), "
                f"buy_signals={action_stats['buy_signals']}, "
                f"sell_signals={action_stats['sell_signals']}, "
                f"actual_trades={action_stats['actual_trades']}, "
                f"total_fitness={total_fitness:.2f}, "
                f"unrealized_pnl={unrealized_pnl:.2f}, "
                f"in_position={in_position}"
            )
        
        # Return total fitness (balance + unrealized_pnl)
        # This matches Erlang behavior where fitness = balance + unrealized_PL
        return total_fitness
    
    def _synchronize_device(self):
        """
        Phase 2: Synchronize device before reading results.
        
        Ensures all GPU operations complete before CPU reads.
        """
        if self.device == 'mps':
            torch.mps.synchronize()
        elif self.device == 'cuda':
            torch.cuda.synchronize()
        # CPU: no synchronization needed
    
    def _execute_timestep(self, t: int):
        """
        Single timestep: sense → forward → act → step
        
        FUSION TARGET: These 4 operations will be fused into 1 kernel (Phase 3)
        """
        # 1. SENSE: Environment → obs_buffer
        self._sense(t)
        
        # 2. FORWARD: obs_buffer → substrate → action_buffer
        self._forward()
        
        # 3. ACT: action_buffer → actuator logic
        self._act()
        
        # 4. STEP: Update environment state
        self._step(t)
    
    def _sense(self, t: int):
        """Aggregate sensor outputs into obs_buffer (concatenate all sensors)"""
        offset = 0
        for sensor in self.sensors:
            sensor_vl = sensor.vl
            sensor_output = self.obs_buffer[offset:offset + sensor_vl]
            sensor.sense(t, self.scape, sensor_output)
            # Debug: Verify sensor output is non-zero (on first timestep)
            if t == 0 and offset == 0:
                import logging
                logger = logging.getLogger('gpu_runtime')  # Use same logger as gpu_runtime
                non_zero_count = (sensor_output != 0.0).sum().item()
                logger.info(f"Timestep {t}: Sensor {sensor.name} output: non_zero={non_zero_count}/{sensor_vl}, min={sensor_output.min().item():.3f}, max={sensor_output.max().item():.3f}")
            offset += sensor_vl
    
    def _forward(self):
        """Substrate forward pass: obs → action"""
        # Track input variation across timesteps (sample at key timesteps)
        if not hasattr(self, '_forward_input_samples'):
            self._forward_input_samples = []
        
        # Sample input at key timesteps (if we can determine current timestep from context)
        # For now, log substrate input stats periodically via a counter
        if not hasattr(self, '_forward_call_count'):
            self._forward_call_count = 0
            import logging
            logger = logging.getLogger('gpu_runtime')
            logger.info(
                f"Substrate forward: input_size={self.obs_buffer.shape[0]}, "
                f"expected_input={self.substrate.layer_sizes[0]}, "
                f"output_size={self.substrate.layer_sizes[-1]}, "
                f"layer_sizes={self.substrate.layer_sizes}"
            )
        
        self._forward_call_count += 1
        
        # Log input variation at sample points
        if self._forward_call_count <= 5 or self._forward_call_count % 100 == 0:
            import logging
            logger = logging.getLogger('gpu_runtime')
            obs_min = self.obs_buffer.min().item()
            obs_max = self.obs_buffer.max().item()
            obs_unique = len(torch.unique(self.obs_buffer))
            self._forward_input_samples.append((self._forward_call_count, obs_min, obs_max, obs_unique))
            logger.info(
                f"Substrate forward call #{self._forward_call_count}: "
                f"obs_buffer min={obs_min:.6f}, max={obs_max:.6f}, unique={obs_unique}, "
                f"sample={[f'{x.item():.3f}' for x in self.obs_buffer[:5]]}"
            )
        
        substrate_output = self.substrate.forward(self.obs_buffer)
        self.action_buffer[:] = substrate_output
    
    def _act(self):
        """Process actuator logic"""
        offset = 0
        for actuator in self.actuators:
            actuator_vl = actuator.vl
            actuator_input = self.action_buffer[offset:offset + actuator_vl]
            actuator.act(actuator_input)
            offset += actuator_vl
    
    def _step(self, t: int):
        """Update environment state"""
        # For now, assume single actuator (FX trading)
        if len(self.actuators) > 0:
            action = self.actuators[0].get_action_scalar()
            self.scape.step(action, t)
    
    # ================================================================
    # UTILITY
    # ================================================================
    
    def get_summary(self) -> dict:
        """Get execution summary"""
        return {
            'agent_id': self.spec.agent_id,
            'generation': self.spec.generation,
            'layer_sizes': self.layer_sizes,
            'num_sensors': len(self.sensors),
            'num_actuators': len(self.actuators),
            'max_timesteps': self.max_timesteps,
            'fitness': self.scape.get_fitness()
        }
    
    def memory_footprint(self) -> int:
        """
        Calculate total GPU memory used (bytes).
        
        Returns:
            Total bytes across all buffers
        """
        total = 0
        
        # Sensor buffer
        total += self.obs_buffer.element_size() * self.obs_buffer.nelement()
        
        # Action buffer
        total += self.action_buffer.element_size() * self.action_buffer.nelement()
        
        # Substrate buffers
        total += self.substrate.memory_footprint()
        
        # Scape buffers (if available)
        if hasattr(self.scape, 'memory_footprint'):
            total += self.scape.memory_footprint()
        
        return total

