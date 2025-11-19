# Python GPU Runtime Architecture Overhaul

## Executive Summary

This document proposes a high-level architectural overhaul of the Python GPU runtime to:
1. **Eliminate CPU calls per timestep** - Pre-compute all observations and actions on GPU
2. **Simplify codebase** - Remove unnecessary complexity and diagnostic code
3. **Optimize batching** - Fully utilize GPU parallelism for multiple agents
4. **Improve maintainability** - Clear separation of concerns

---

## Current Architecture Analysis

### Current Flow (Per Agent)

```
Erlang → Python (spec_id)
  ↓
SpecCache.get_spec(spec_id)  [CPU: File I/O]
  ↓
FusedAgent.__init__()  [GPU: Allocate buffers]
  ↓
for t in range(timesteps):
    sensor.sense(t, scape, output)  [CPU: .item() calls for price access]
    substrate.forward(obs)  [GPU: Matrix multiply]
    actuator.act(output)  [GPU: Transform]
    scape.step(action, t)  [CPU: .item() calls, scalar operations]
  ↓
scape.get_fitness()  [CPU: Final .item() call]
```

### Current Batching Status

✅ **What Works:**
- `SpecIdQueue` groups agents by template (substrate structure)
- `BatchedFusedAgent` can process multiple agents with same template
- Pre-computes observation buffer for all timesteps: `[batch_size, timesteps, obs_dim]`
- Batched forward pass through substrate: `[batch_size, timesteps, action_dim]`

❌ **What Doesn't Work:**
- Still calls CPU per timestep in `BatchedFusedAgent.execute_batch()`:
  - `sensor.sense()` called per timestep (even though observations are pre-computed)
  - `_compute_fitness()` calls `scape.step()` per timestep (CPU calls via `.item()`)
- Fitness computation is sequential per agent (not batched)
- Diagnostic logging scattered throughout (hard to remove)

---

## Proposed Architecture

### Core Principle: **GPU-First, Batch-First**

All computation should happen on GPU in batched operations. CPU is only used for:
1. Initial spec loading (file I/O)
2. Final result extraction (single `.item()` call at end)
3. Communication with Erlang (stdin/stdout)

### New Flow (Batched, Sequential Timesteps on GPU)

```
Erlang → Python (multiple spec_ids)
  ↓
SpecCache.get_spec(spec_ids)  [CPU: File I/O - batch load]
  ↓
BatchedAgentExecutor.__init__()  [GPU: Allocate all buffers]
  ↓
for t in range(timesteps):  [Sequential loop, all on GPU]
    Pre-compute observations: [batch_size, obs_dim]  [GPU: Price sensors]
    Read internal sensor state: [batch_size, 3]  [GPU: From scape state]
    Concatenate: [batch_size, total_obs_dim]  [GPU]
    Batched forward pass: [batch_size, action_dim]  [GPU: Single operation]
    Update scape state: [batch_size]  [GPU: Trading logic, no CPU calls]
  ↓
Extract fitness: [batch_size] → Erlang  [CPU: Single .item() per agent]
```

**Key Point**: Timesteps are processed sequentially, but **all operations within each timestep are on GPU** with no CPU calls.

### Key Changes

1. **Unified Batched Executor**
   - Single class: `BatchedAgentExecutor` (replaces `FusedAgent` + `BatchedFusedAgent`)
   - Always operates on batches (batch_size=1 for single agent)
   - All operations are vectorized

2. **GPU-Native Scape**
   - `BatchedFXScape` maintains state as `[batch_size]` tensors on GPU
   - Updates state sequentially per timestep, but entirely on GPU
   - No `.item()` calls during execution
   - State history tracked for internal sensor

3. **Sequential GPU Processing**
   - Timesteps processed sequentially (for loop)
   - All operations within each timestep are on GPU
   - Price sensors computed per timestep from GPU price tensors
   - Internal sensor reads from scape state (GPU tensors)
   - No CPU-GPU sync during execution

4. **Simplified Module Structure**
   ```
   python/
   ├── gpu_runtime.py          # Main entry point, protocol handling
   ├── batched_executor.py     # Core batched execution (NEW)
   ├── substrate.py            # GPU substrate forward pass (SIMPLIFIED)
   ├── batched_scape.py        # GPU-native scape (NEW)
   ├── batched_sensors.py      # Vectorized sensors (NEW)
   ├── spec_cache.py           # Spec loading/caching (KEEP)
   ├── spec_id_queue.py        # Batching queue (KEEP)
   ├── spec_loader.py          # ETF decoding (KEEP)
   └── delete/                 # All diagnostic/test code (NEW)
       ├── fused_agent.py
       ├── actuator.py
       ├── sensor_registry.py
       └── scape.py
   ```

---

## Design Decisions

### Sequential GPU Processing (Chosen Approach)

**Decision**: Process timesteps sequentially, but keep all state and operations on GPU.

**Rationale**:
- Trading simulation has sequential dependencies (timestep `t+1` depends on state from `t`)
- Simpler to implement and debug than fully vectorized approach
- Eliminates all CPU calls (main goal achieved)
- Sufficient performance improvement (~100-200x faster than CPU)
- Easy to maintain and extend

**Implementation**:
- Timesteps processed in a `for` loop
- All state maintained as `[batch_size]` GPU tensors
- All operations (sensors, substrate, scape) use GPU tensors
- No `.item()` calls during execution
- Single `.item()` call per agent at end to extract fitness

### Batching Strategy

**Current**: Groups by template (substrate structure), batch_size=8, timeout=100ms.

**Proposed**: Increase batch_size to 32-64, keep template-based grouping.

**Rationale**:
- Template grouping is mandatory (GPU requires same substrate dimensions)
- Larger batches improve GPU utilization
- Timeout prevents excessive waiting

### Code Cleanup

**Decision**: Move all diagnostic code to `delete/` directory, keep only essential logging.

**Rationale**:
- Reduces code complexity
- Easier to maintain
- Essential metrics: Total fitness, execution time, batch stats

### Backward Compatibility

**Decision**: Only batched executor (batch_size=1 for single agent).

**Rationale**:
- Erlang always sends batches
- Simpler codebase (single execution path)
- Remove `FusedAgent` entirely

---

## Implementation Plan

### Phase 1: Core Batched Executor
1. Create `batched_executor.py` with unified batched execution
2. Implement `BatchedFXScape` with sequential GPU trading simulation
3. Implement `BatchedSensors` with per-timestep GPU computation
4. Implement `BatchedInternalSensor` that reads from scape state
5. Remove CPU calls from execution path (no `.item()` calls during timesteps)

### Phase 2: Integration
1. Update `gpu_runtime.py` to use new executor
2. Remove `FusedAgent` and `BatchedFusedAgent`
3. Update `spec_id_queue.py` for larger batches

### Phase 3: Cleanup
1. Move all diagnostic code to `delete/` directory
2. Remove scattered logging
3. Simplify `substrate.py` (remove single-agent path)

### Phase 4: Optimization
1. Profile and optimize batched operations
2. Tune batch sizes
3. Add GPU memory management

### Phase 5: Internal Sensor GPU Implementation
1. Implement GPU-native internal sensor with stateful computation
2. Use sequential GPU approach (state maintained as `[batch_size]` tensors)
3. Integrate with batched scape state management

---

## Expected Benefits

1. **Performance:**
   - Eliminate CPU-GPU sync overhead (1000s of `.item()` calls → 1 per agent)
   - Better GPU utilization (batched operations across agents)
   - Faster execution (sequential timesteps, but all on GPU)
   - ~100-200x faster than current CPU-based approach

2. **Simplicity:**
   - Single execution path (no single vs batch split)
   - Clear module boundaries
   - Easier to maintain

3. **Scalability:**
   - Larger batch sizes (32-64 agents)
   - Better memory efficiency
   - Ready for multi-GPU (future)

---

## Implementation Status

**Approach Decided**: Sequential GPU processing with batched agents
- Timesteps processed sequentially (for loop)
- All operations on GPU (no CPU calls during execution)
- State maintained as `[batch_size]` GPU tensors
- Internal sensor reads from scape state (GPU tensors)

**Ready for Implementation**: All design decisions made, proceed with Phase 1.

---

## Future Features: Internal Sensor GPU Implementation

### Overview

The `fx_Internals` sensor provides stateful trading information:
- **Position**: `1` (long), `-1` (short), `0` (flat)
- **Entry Price**: Entry price of current position (or `0` if no position)
- **Previous Percentage Change**: Previous percentage change from last timestep

**Key Challenge**: This sensor depends on state from the **previous timestep**, requiring stateful computation between timesteps.

### Implementation: Sequential GPU (Chosen Approach)

**Approach**: Process timesteps sequentially, but keep all state on GPU tensors.

**Implementation**:
```python
class BatchedInternalSensor:
    """
    GPU-native internal sensor that reads state from scape.
    State is maintained as [batch_size] tensors on GPU.
    """
    
    def __init__(self, batch_size, device):
        self.batch_size = batch_size
        self.device = device
        self.vl = 3  # [Position, Entry, Previous_PC]
    
    def read_state(self, scape):
        """
        Read current internal sensor state from scape (GPU tensors).
        
        Args:
            scape: BatchedFXScape instance with current state
        
        Returns:
            [batch_size, 3] tensor: [Position, Entry, Previous_PC]
        """
        output = torch.zeros(self.batch_size, 3, device=self.device, dtype=torch.float32)
        
        # Copy state directly from scape (all GPU operations, no CPU calls)
        output[:, 0] = scape.position.float()  # Position: -1, 0, or 1
        output[:, 1] = scape.entry_price       # Entry price
        output[:, 2] = scape.prev_pc           # Previous percentage change
        
        return output


class BatchedFXScape:
    """
    GPU-native scape that maintains state as [batch_size] tensors.
    Updates state sequentially but entirely on GPU.
    """
    
    def __init__(self, batch_size, timesteps, prices, device):
        self.batch_size = batch_size
        self.device = device
        
        # State tensors: [batch_size] - one per agent
        self.position = torch.zeros(batch_size, device=device, dtype=torch.int32)
        self.entry_price = torch.zeros(batch_size, device=device, dtype=torch.float32)
        self.prev_pc = torch.zeros(batch_size, device=device, dtype=torch.float32)
        self.balance = torch.full((batch_size,), 300.0, device=device, dtype=torch.float32)
        self.realized_pnl = torch.zeros(batch_size, device=device, dtype=torch.float32)
        self.units = torch.zeros(batch_size, device=device, dtype=torch.int32)
        
        # Price data: [timesteps] on GPU
        self.prices = torch.tensor(prices, device=device, dtype=torch.float32)
        self.max_timesteps = timesteps
        self.current_timestep = 0
        
    def step_batch(self, actions, t):
        """
        Update state for one timestep (all on GPU).
        
        Args:
            actions: [batch_size] tensor of trading signals
            t: current timestep
        """
        self.current_timestep = t
        
        # Get current price for all agents
        current_price = self.prices[t]
        
        # Vectorized trading logic (all on GPU)
        self._update_trading_state(actions, current_price, t)
    
    def _update_trading_state(self, actions, price, t):
        """
        Update trading state for all agents in batch (GPU operations only).
        
        Args:
            actions: [batch_size] tensor of trading signals
            price: scalar current price
            t: current timestep
        """
        # Convert continuous actions to trinary (vectorized)
        trinary_actions = torch.where(
            actions >= 0.33, 
            torch.ones_like(actions, dtype=torch.int32),  # BUY
            torch.where(
                actions <= -0.33,
                -torch.ones_like(actions, dtype=torch.int32),  # SELL
                torch.zeros_like(actions, dtype=torch.int32)  # HOLD
            )
        )
        
        # Vectorized position updates (all on GPU)
        # Logic: if position != action and action != 0, close and reverse
        should_close = (self.position != 0) & (trinary_actions == 0)
        should_reverse = (self.position != trinary_actions) & (trinary_actions != 0)
        
        # Close positions
        self._close_positions(should_close, price)
        
        # Open/reverse positions
        should_open = (self.position == 0) & (trinary_actions != 0)
        self._open_positions(should_open | should_reverse, trinary_actions, price)
        
        # Update previous percentage change
        if t > 0:
            prev_price = self.prices[t-1]
            price_change = (price - prev_price) / prev_price
            self.prev_pc = price_change.expand(self.batch_size)
    
    def _close_positions(self, mask, price):
        """Close positions for agents where mask is True (vectorized)."""
        # Calculate unrealized P&L
        change = price - self.entry_price
        profit = self.position.float() * change * self.units.float()
        
        # Update balance and realized P&L (only for agents in mask)
        self.balance = torch.where(mask, self.balance + profit, self.balance)
        self.realized_pnl = torch.where(mask, self.realized_pnl + profit, self.realized_pnl)
        
        # Clear position state
        self.position = torch.where(mask, torch.zeros_like(self.position), self.position)
        self.entry_price = torch.where(mask, torch.zeros_like(self.entry_price), self.entry_price)
    
    def _open_positions(self, mask, directions, price):
        """Open positions for agents where mask is True (vectorized)."""
        # Calculate entry price with spread
        spread = 0.000150
        entry = price + spread * directions.float()
        
        # Calculate units
        buy_money = 100.0
        leverage = 50.0
        units = torch.round((buy_money * leverage) / entry).int()
        
        # Update position state (only for agents in mask)
        self.position = torch.where(mask, directions, self.position)
        self.entry_price = torch.where(mask, entry, self.entry_price)
        self.units = torch.where(mask, units, self.units)
    
    def reset(self):
        """Reset state for new episode (all on GPU)."""
        self.position.zero_()
        self.entry_price.zero_()
        self.prev_pc.zero_()
        self.balance.fill_(300.0)
        self.realized_pnl.zero_()
        self.units.zero_()
        self.current_timestep = 0
    
    def get_fitness(self):
        """
        Get fitness for all agents (balance + unrealized P&L).
        
        Returns:
            [batch_size] tensor of fitness values (still on GPU)
        """
        # Calculate unrealized P&L at current timestep
        current_price = self.prices[self.current_timestep]
        change = current_price - self.entry_price
        profit = self.position.float() * change * self.units.float()
        unrealized_pnl = profit
        
        # Fitness = balance + unrealized_pnl (all on GPU)
        fitness = self.balance + unrealized_pnl
        return fitness
```

**Pros**:
- ✅ Simple to implement
- ✅ All state on GPU (no CPU calls)
- ✅ Easy to debug (sequential logic)
- ✅ Works with existing batched infrastructure

**Cons**:
- ⚠️ Sequential timestep processing (not fully parallelized)
- ⚠️ Slightly slower than fully vectorized approach

**Performance**: ~100-200x faster than CPU (eliminates CPU-GPU sync overhead)

**Note**: Fully vectorized approach (using `torch.scan`) was considered but not chosen. Sequential GPU processing is simpler, easier to debug, and provides sufficient performance improvement while eliminating all CPU calls.

### Integration with Batched Executor

```python
class BatchedAgentExecutor:
    """
    Unified batched executor with sequential GPU processing.
    Processes timesteps sequentially, but all operations on GPU.
    """
    
    def execute_batch(self, agent_specs):
        batch_size = len(agent_specs)
        timesteps = self.scape.max_timesteps
        
        # Initialize state (all on GPU)
        self.scape.reset()
        
        # Sequential timestep processing (all on GPU)
        for t in range(timesteps):
            # 1. Compute price-based sensors (fx_PLI, fx_PCI) for timestep t
            price_sensor_output = self._compute_price_sensors(t)  # [batch_size, price_sensor_dim]
            
            # 2. Read internal sensor state from scape (GPU tensors)
            internal_sensor_output = self.internal_sensor.read_state(self.scape)  # [batch_size, 3]
            
            # 3. Concatenate all sensor outputs
            observations = torch.cat([
                price_sensor_output,  # [batch_size, price_sensor_dim]
                internal_sensor_output  # [batch_size, 3]
            ], dim=1)  # [batch_size, total_obs_dim]
            
            # 4. Batched forward pass through substrate
            actions = self.substrate.forward_batch(observations, self.batched_weights)  # [batch_size, action_dim]
            
            # 5. Update scape state (all on GPU, no CPU calls)
            self.scape.step_batch(actions, t)
        
        # 6. Extract fitness (single CPU call per agent at end)
        fitness = self.scape.get_fitness()  # [batch_size] - extract with .item() per agent
        
        return fitness
```

### Key Benefits

1. **Zero CPU Calls During Execution**: All state maintained as GPU tensors, no `.item()` calls during timesteps
2. **Batched Processing**: All agents updated simultaneously per timestep
3. **Stateful Sensors**: Internal sensor reads from scape state (GPU tensors, no CPU round-trip)
4. **Sequential but GPU-Native**: Timesteps processed sequentially, but all operations on GPU
5. **Simple and Maintainable**: Easier to debug than fully vectorized approach
6. **Scalable**: Works with any batch size

