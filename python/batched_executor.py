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
import time
from typing import List, Dict, Any, Tuple

from batched_sensors import SensorBank
from batched_scape import BatchedFXScape
from spec_loader import AgentSpec
import config

# Lightweight logging (one line per call, easy to comment out)
def log_gpu(msg: str):
    """Lightweight GPU logging - one line, easy to disable."""
    logging.getLogger('gpu_runtime').info(f"GPU: {msg}")


# ===================================================================
# BatchedForward: Scripted Forward Pass
# ===================================================================

class BatchedForward(torch.nn.Module):
    """
    Scripted batched forward pass module.
    Holds weight buffers and performs forward pass using torch.bmm.
    """
    
    def __init__(self, batched_weights: List[torch.Tensor], device: str):
        """
        Initialize forward module with batched weights.
        
        Args:
            batched_weights: List of [batch_size, to_dim, from_dim] weight tensors
            device: Target device
        """
        super().__init__()
        self.device = device
        
        # Register weights as buffers (for TorchScript compatibility)
        for i, weights in enumerate(batched_weights):
            # Ensure contiguous and register
            weights_contig = weights.contiguous()
            self.register_buffer(f'weights_{i}', weights_contig)
        
        self.num_layers = len(batched_weights)
    
    def forward(self, activation: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through all layers.
        
        Args:
            activation: [batch_size, input_dim] input tensor
        
        Returns:
            [batch_size, output_dim] output tensor
        """
        # Forward through layers using batched matrix multiplication
        for i in range(self.num_layers):
            weights = getattr(self, f'weights_{i}')  # [batch_size, to_dim, from_dim]
            
            # Batched matrix multiply: weights @ activation
            # activation: [batch_size, from_dim] -> [batch_size, from_dim, 1]
            activation = torch.bmm(
                weights,  # [batch_size, to_dim, from_dim]
                activation.unsqueeze(-1)  # [batch_size, from_dim, 1]
            ).squeeze(-1)  # [batch_size, to_dim]
            
            # Apply activation (tanh)
            activation = torch.tanh(activation)
        
        return activation


# ===================================================================
# FusedEpisodeLoop: Scripted Fused Episode Loop
# ===================================================================

class FusedEpisodeLoop(torch.nn.Module):
    """
    Scripted fused episode loop: sense -> forward -> act for all timesteps.
    Eliminates per-step Python overhead by fusing the entire loop into a scripted function.
    """
    
    def __init__(
        self,
        forward_module: BatchedForward,
        cache_tensors: List[torch.Tensor],
        cache_slices: List[Tuple[int, int]],
        internal_slice: Tuple[int, int],
        obs_dim: int,
        batch_size: int,
        leverage: float,
        buy_money: float,
        spread: float,
        initial_balance: float,
        max_timesteps: int
    ):
        """
        Initialize fused episode loop.
        
        Args:
            forward_module: Scripted forward pass module
            cache_tensors: List of [timesteps, vl] cache tensors for cached sensors
            cache_slices: List of (start, end) slice offsets matching cache_tensors
            internal_slice: (start, end) slice offset for internal sensor, or None
            obs_dim: Total observation dimension
            batch_size: Batch size
            leverage, buy_money, spread, initial_balance: Trading parameters
            max_timesteps: Maximum timesteps (for goal flag at end)
        """
        super().__init__()
        self.forward_module = forward_module
        self.cache_tensors = cache_tensors
        self.cache_slices = cache_slices
        self.internal_slice = internal_slice
        self.obs_dim = obs_dim
        self.batch_size = batch_size
        self.leverage = leverage
        self.buy_money = buy_money
        self.spread = spread
        self.initial_balance = initial_balance
        self.max_timesteps = max_timesteps
        
        # Store cache tensors as a simple list
        # TorchScript supports list indexing, and this avoids wrapper overhead
        # If TorchScript fails, eager mode will work fine with this structure
        self.cache_list = [cache.contiguous() for cache in cache_tensors]
    
    def forward(
        self,
        obs_buffer: torch.Tensor,
        action_buffer: torch.Tensor,
        prices: torch.Tensor,
        position: torch.Tensor,
        entry_price: torch.Tensor,
        prev_pc: torch.Tensor,
        balance: torch.Tensor,
        realized_pnl: torch.Tensor,
        units: torch.Tensor,
        goal_flags: torch.Tensor,
        chunk_start: int,
        chunk_end: int,
        time_stride: int
    ) -> None:
        """
        Execute fused episode loop for timesteps [chunk_start, chunk_end) with stride.
        All state tensors are modified in-place.
        
        Args:
            obs_buffer: [batch_size, obs_dim] observation buffer (modified in-place)
            action_buffer: [batch_size, action_dim] action buffer (modified in-place)
            prices: [timesteps] price tensor
            position, entry_price, prev_pc, balance, realized_pnl, units: [batch_size] state tensors (modified in-place)
            goal_flags: [batch_size] boolean goal flags (modified in-place)
            chunk_start: Starting timestep (inclusive)
            chunk_end: Ending timestep (exclusive)
            time_stride: Process every Nth timestep (1 = all timesteps)
        """
        # Pre-allocate scratch buffers (reused every step)
        scratch_trinary = torch.zeros(self.batch_size, device=position.device, dtype=torch.int32)
        scratch_unrealized = torch.zeros(self.batch_size, device=position.device, dtype=torch.float32)
        
        # Loop over timesteps in chunk with stride
        t = chunk_start
        while t < chunk_end:
            # 1. SENSE: Fill obs_buffer from cache tensors
            obs_buffer.zero_()  # Clear buffer
            
            # Fill cached sensors
            # Simple list indexing - works in both TorchScript and eager mode
            for i, (start, end) in enumerate(self.cache_slices):
                cache = self.cache_list[i]  # [timesteps, vl]
                cache_t = cache[t]  # [vl]
                # Broadcast to batch: [batch_size, vl]
                obs_buffer[:, start:end] = cache_t.unsqueeze(0).expand(self.batch_size, -1)
            
            # Fill internal sensor (reads from scape state)
            if self.internal_slice is not None:
                start, end = self.internal_slice
                obs_buffer[:, start] = position.float()  # Position
                obs_buffer[:, start + 1] = entry_price  # Entry price
                obs_buffer[:, start + 2] = prev_pc  # Previous PC
            
            # 2. FORWARD: Substrate forward pass
            action_buffer[:] = self.forward_module(obs_buffer)
            
            # 3. ACT & STEP: Update scape state (fused)
            actions = action_buffer[:, 0]  # [batch_size]
            current_price = prices[t]
            
            # Trinary action decode
            scratch_trinary[:] = torch.where(
                actions >= 0.33,
                torch.ones_like(actions, dtype=torch.int32),
                torch.where(
                    actions <= -0.33,
                    -torch.ones_like(actions, dtype=torch.int32),
                    torch.zeros_like(actions, dtype=torch.int32)
                )
            )
            
            # Compute masks
            has_position = position != 0
            should_close = has_position & (scratch_trinary == 0)
            should_reverse = has_position & (position != scratch_trinary) & (scratch_trinary != 0)
            should_open = ~has_position & (scratch_trinary != 0)
            
            # Unrealized P&L compute
            change = current_price - entry_price
            scratch_unrealized[:] = position.float() * change * units.float()
            
            # Close positions (for close or reverse)
            close_mask = should_close | should_reverse
            balance[:] = torch.where(close_mask, balance + scratch_unrealized, balance)
            realized_pnl[:] = torch.where(close_mask, realized_pnl + scratch_unrealized, realized_pnl)
            position[:] = torch.where(close_mask, torch.zeros_like(position), position)
            entry_price[:] = torch.where(close_mask, torch.zeros_like(entry_price), entry_price)
            units[:] = torch.where(close_mask, torch.zeros_like(units), units)
            prev_pc[:] = torch.where(close_mask, torch.zeros_like(prev_pc), prev_pc)
            
            # Open positions (for new or reverse)
            open_mask = should_open | should_reverse
            entry = current_price + self.spread * scratch_trinary.float()
            units_new = torch.round((self.buy_money * self.leverage) / entry).int()
            position[:] = torch.where(open_mask, scratch_trinary, position)
            entry_price[:] = torch.where(open_mask, entry, entry_price)
            units[:] = torch.where(open_mask, units_new, units)
            prev_pc[:] = torch.where(open_mask, torch.zeros_like(prev_pc), prev_pc)
            
            # Update prev_pc for agents in position
            in_position = position != 0
            change = current_price - entry_price
            percentage_change = torch.where(
                entry_price > 0,
                (change / entry_price) * 100.0,
                torch.zeros_like(change)
            )
            prev_pc[:] = torch.where(in_position, percentage_change, prev_pc)
            
            # Update goal flags (net_worth <= 100 or t == max_timesteps-1)
            unrealized = position.float() * (current_price - entry_price) * units.float()
            net_worth = balance + unrealized
            balance_halt = net_worth <= 100.0
            end_of_episode = (t == self.max_timesteps - 1)
            goal_flags[:] = goal_flags | balance_halt | end_of_episode
            
            # Advance timestep
            t += time_stride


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
        init_start = time.perf_counter()
        self.logger = logging.getLogger('gpu_runtime')
        self.device = device
        self.batch_size = len(agent_specs)
        self.specs = agent_specs
        
        if self.batch_size == 0:
            raise ValueError("BatchedAgentExecutor requires at least one spec")
        
        # Use first spec as template
        template = agent_specs[0]
        
        # Extract configuration
        # Episode length comes from scape_data.timesteps (e.g., 800)
        # Do not clamp to tuning.max_attempts; scape window drives runtime
        self.timesteps = template.scape_data.timesteps
        
        # Validate that price data is long enough for the requested timesteps
        price_data_length = len(template.scape_data.prices)
        if price_data_length < self.timesteps:
            raise ValueError(
                f"Insufficient price data: need {self.timesteps} timesteps, "
                f"but only have {price_data_length} prices"
            )
        
        log_gpu(f"BatchedExecutor init: batch_size={self.batch_size} timesteps={self.timesteps} device={device}")
        
        # 1. Stack weights for batch execution: [batch_size, to_dim, from_dim] per layer
        stack_start = time.perf_counter()
        self.batched_weights = self._stack_weights(agent_specs)
        # Ensure contiguous for optimal performance
        self.batched_weights = [w.contiguous() for w in self.batched_weights]
        stack_ms = (time.perf_counter() - stack_start) * 1000.0
        
        # Build scripted forward module
        forward_start = time.perf_counter()
        self.forward_module = BatchedForward(self.batched_weights, device=device)
        # Script/compile for optimal performance (if supported)
        # Note: MPS may not support TorchScript, so we try and fallback gracefully
        forward_scripted = False
        try:
            with torch.no_grad():
                self.forward_module = torch.jit.script(self.forward_module)
            forward_scripted = True
            self.logger.info("FORWARD_SCRIPTED | status=success")
        except Exception as e:
            # Fallback to eager mode (still fast, just not scripted)
            self.logger.info(f"FORWARD_SCRIPTED | status=failed error={str(e)[:100]} mode=eager")
        forward_ms = (time.perf_counter() - forward_start) * 1000.0
        
        # 2. Build SensorBank with precomputed caches (fast path)
        sensors_start = time.perf_counter()
        sensor_configs = [self._sensor_config_to_dict(s) for s in template.sensors]
        prices_tensor = torch.tensor(
            template.scape_data.prices,
            device=device,
            dtype=torch.float32
        )
        self.sensor_bank = SensorBank(
            sensor_configs=sensor_configs,
            prices=prices_tensor,
            device=device,
            batch_size=self.batch_size,
            timesteps=self.timesteps,
            scape_data=template.scape_data
        )
        sensors_ms = (time.perf_counter() - sensors_start) * 1000.0
        
        # 3. Build Batched Scape
        # Get prices from scape_data (already loaded as numpy array)
        scape_start = time.perf_counter()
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
        scape_ms = (time.perf_counter() - scape_start) * 1000.0
        
        # 4. Pre-allocate buffers
        buffers_start = time.perf_counter()
        self._allocate_buffers()
        buffers_ms = (time.perf_counter() - buffers_start) * 1000.0
        
        # 5. Build fused episode loop module (scripted fast path)
        loop_start = time.perf_counter()
        self.chunk_size = config.GPU_CHUNK_SIZE
        self.time_stride = config.GPU_TIME_STRIDE
        
        # Get cache tensors and slices from sensor bank
        cache_tensors = self.sensor_bank.get_cache_tensors()
        cache_slices = self.sensor_bank.get_cache_slices()
        internal_slice = self.sensor_bank.get_internal_slice()
        obs_dim = sum(end - start for start, end in self.sensor_bank.slice_metadata)
        
        # Build fused loop module
        self.fused_loop = FusedEpisodeLoop(
            forward_module=self.forward_module,
            cache_tensors=cache_tensors,
            cache_slices=cache_slices,
            internal_slice=internal_slice,
            obs_dim=obs_dim,
            batch_size=self.batch_size,
            leverage=self.scape.leverage,
            buy_money=self.scape.buy_money,
            spread=self.scape.spread,
            initial_balance=self.scape.initial_balance,
            max_timesteps=self.timesteps
        )
        
        # Try to script the fused loop (may fail on MPS, fallback to eager)
        loop_scripted = False
        try:
            with torch.no_grad():
                self.fused_loop = torch.jit.script(self.fused_loop)
            loop_scripted = True
            self.logger.info("LOOP_SCRIPTED | status=success")
        except Exception as e:
            self.logger.info(f"LOOP_SCRIPTED | status=failed error={str(e)[:100]} mode=eager")
        
        # Verify scripted status (double-check using multiple methods)
        forward_type_name = type(self.forward_module).__name__
        loop_type_name = type(self.fused_loop).__name__
        
        # Check if scripted: ScriptModule, RecursiveScriptModule, or has _c attribute
        forward_is_scripted = (
            'Script' in forward_type_name or 
            hasattr(self.forward_module, '_c') or
            hasattr(self.forward_module, 'graph')
        )
        loop_is_scripted = (
            'Script' in loop_type_name or 
            hasattr(self.fused_loop, '_c') or
            hasattr(self.fused_loop, 'graph')
        )
        
        self.logger.info(
            f"SCRIPT_VERIFY | forward_scripted={forward_is_scripted} loop_scripted={loop_is_scripted} "
            f"forward_type={forward_type_name} loop_type={loop_type_name}"
        )
        
        loop_ms = (time.perf_counter() - loop_start) * 1000.0
        
        total_ms = (time.perf_counter() - init_start) * 1000.0
        self.logger.info(
            f"INIT_TIMING | batch_size={self.batch_size} timesteps={self.timesteps} "
            f"stack_ms={stack_ms:.1f} forward_compile_ms={forward_ms:.1f} "
            f"sensors_ms={sensors_ms:.1f} scape_ms={scape_ms:.1f} "
            f"buffers_ms={buffers_ms:.1f} loop_compile_ms={loop_ms:.1f} total_ms={total_ms:.1f}"
        )
    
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
        # Observation dimension: sum of all sensor VLs (from sensor_bank)
        obs_dim = sum(end - start for start, end in self.sensor_bank.slice_metadata)
        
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
        Uses fused episode loop for optimal performance.
        
        Returns:
            List of result dicts [{agent_id, fitness, cycles, goal}]
        """
        start_time = time.perf_counter()
        
        # Reset scape state
        self.scape.reset()
        
        # Run fused episode loop (all on GPU, no Python per-step)
        self._run_episode()
        
        self._sync_device()
        exec_time_ms = int((time.perf_counter() - start_time) * 1000)
        log_gpu(f"Episode complete: batch_size={self.batch_size} timesteps={self.timesteps} exec_time_ms={exec_time_ms}")
        self.logger.info(
            f"EPISODE_TIMING | batch_size={self.batch_size} timesteps={self.timesteps} "
            f"exec_ms={exec_time_ms}"
        )
        
        # EXTRACT FITNESS: Get fitness and halt flags for all agents
        fitness_tensor, goal_flags = self.scape.get_fitness_and_goals()  # [batch_size] on GPU
        
        # Convert to results (CPU transfer only at end)
        results = []
        for i, spec in enumerate(self.specs):
            fitness = fitness_tensor[i].item()  # CPU call only at end
            goal = goal_flags[i].item() if goal_flags is not None else False
            results.append({
                'agent_id': spec.agent_id,
                'fitness': fitness,
                'cycles': self.timesteps,
                'goal': goal
            })
        
        return results
    
    def _run_episode(self):
        """
        Fused episode loop: sense -> forward -> act for all timesteps.
        Uses scripted chunked execution to eliminate per-step Python overhead.
        All operations on GPU, no Python per-step overhead.
        """
        with torch.no_grad():
            # Process timesteps in chunks using scripted fused loop
            # Outer loop only advances chunk_start; inner loop is scripted
            chunk_start = 0
            while chunk_start < self.timesteps:
                chunk_end = min(chunk_start + self.chunk_size, self.timesteps)
                
                # Call scripted fused loop for this chunk
                # All state tensors are passed and modified in-place
                self.fused_loop(
                    obs_buffer=self.obs_buffer,
                    action_buffer=self.action_buffer,
                    prices=self.scape.prices,
                    position=self.scape.position,
                    entry_price=self.scape.entry_price,
                    prev_pc=self.scape.prev_pc,
                    balance=self.scape.balance,
                    realized_pnl=self.scape.realized_pnl,
                    units=self.scape.units,
                    goal_flags=self.scape.goal_flags,
                    chunk_start=chunk_start,
                    chunk_end=chunk_end,
                    time_stride=self.time_stride
                )
                
                # Update scape's current_timestep for goal flag at end
                self.scape.current_timestep = chunk_end - 1
                
                # Advance to next chunk
                chunk_start = chunk_end
            
            # Ensure goal flag is set at the very end of episode (t == timesteps-1)
            # This handles cases where stride might skip the last timestep
            if self.timesteps > 0:
                final_t = self.timesteps - 1
                self.scape.current_timestep = final_t
                # Set goal flag for end of episode
                self.scape.goal_flags[:] = self.scape.goal_flags | True
    

    def _sync_device(self):
        """Synchronize device to get accurate timing when using accelerators."""
        try:
            if self.device.startswith('cuda') and torch.cuda.is_available():
                torch.cuda.synchronize()
            elif self.device == 'mps' and hasattr(torch, "mps") and torch.mps.is_available():
                torch.mps.synchronize()
        except Exception:
            # Do not fail if sync is unsupported
            pass
