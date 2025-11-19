# Current Batching Implementation Status

## Overview

Your Python codebase **DOES have batching infrastructure**, but it's not fully utilized and still makes CPU calls per timestep.

---

## What's Currently Implemented

### 1. **Spec ID Queue** (`spec_id_queue.py`)
✅ **Status: Working**

- Groups agents by template (substrate structure: `densities`, `linkform`)
- Queues spec IDs until batch is ready (size=8 or timeout=100ms)
- Template-based grouping is **MANDATORY** (GPU requires same substrate dimensions)

**Key Code:**
```python
class SpecIdQueue:
    def __init__(self, batch_size: int = 8, timeout_ms: int = 100):
        self.template_queues: Dict[Tuple, deque] = defaultdict(deque)
    
    def add(self, spec_id: str, agent_id: str, template: Optional[Tuple] = None):
        # Groups by template (densities, linkform)
        template = (tuple(spec.substrate.densities), spec.substrate.linkform)
        self.template_queues[template].append(queued)
```

### 2. **Batch Manager** (`gpu_runtime.py`)
✅ **Status: Working**

- Executes batches of agents with same template
- Loads specs from cache/filesystem
- Calls `BatchedFusedAgent.execute_batch()`

**Key Code:**
```python
class BatchManager:
    def execute_batch_from_spec_ids(self, spec_ids: List[str], device: str):
        # Load specs
        specs = [cache.get_spec(spec_id) for spec_id in spec_ids]
        
        # Execute batch (only loaded specs)
        results = self.execute_batch(specs, device)
        
        # Map results back to spec IDs
        return spec_id_results
```

### 3. **Batched Fused Agent** (`gpu_runtime.py`)
⚠️ **Status: Partially Working**

- Pre-computes observation buffer: `[batch_size, timesteps, obs_dim]` ✅
- Batched forward pass through substrate: `[batch_size, timesteps, action_dim]` ✅
- **BUT:** Still calls CPU per timestep for fitness computation ❌

**Key Code:**
```python
class BatchedFusedAgent:
    def execute_batch(self):
        # Pre-compute observations (GOOD - all timesteps at once)
        obs_buffer = torch.zeros(self.batch_size, timesteps, obs_dim, device=self.device)
        for t in range(timesteps):
            for sensor in self.sensors:
                sensor.sense(t, self.scape, sensor_output)  # Still per-timestep
            obs_buffer[:, t, :] = sensor_output_buf.expand(self.batch_size, -1)
        
        # Batched forward pass (GOOD - GPU operation)
        actions = self.substrate.forward_batch(obs_buffer, self.batched_weights)
        
        # Fitness computation (BAD - CPU calls per agent, per timestep)
        for agent_idx, spec in enumerate(self.agent_specs):
            agent_actions = actions[agent_idx]  # [timesteps, action_dim]
            fitness = self._compute_fitness(agent_actions, spec.scape_data)
            # _compute_fitness calls scape.step() per timestep with .item() calls
```

### 4. **Protocol** (`gpu_runtime.py` main loop)
✅ **Status: Working**

- Receives spec IDs from Erlang: `"EVAL <spec_id> <agent_id>\n"`
- Queues spec IDs by template
- Flushes ready batches
- Sends results: `"RESULT <spec_id> <agent_id> <fitness> <cycles> <time> <goal>\n"`

**Key Code:**
```python
def main():
    runtime = GPURuntime()
    while True:
        line = read_line_from_stdin()
        runtime._handle_spec_id_message(line)  # Adds to queue
        runtime._flush_ready_batches()  # Executes ready batches
```

---

## Current Batching Flow

```
Erlang sends: "EVAL spec_id_1 agent_id_1"
Erlang sends: "EVAL spec_id_2 agent_id_2"
Erlang sends: "EVAL spec_id_3 agent_id_3"
  ↓
SpecIdQueue.add() for each (groups by template)
  ↓
When batch_size=8 or timeout=100ms:
  ↓
BatchManager.execute_batch_from_spec_ids([spec_id_1, spec_id_2, ...])
  ↓
Load specs from cache/filesystem
  ↓
BatchedFusedAgent.execute_batch()
  ├─ Pre-compute obs_buffer: [batch_size, timesteps, obs_dim]  ✅ GPU
  ├─ Batched forward: [batch_size, timesteps, action_dim]  ✅ GPU
  └─ Fitness (per agent):  ❌ CPU calls per timestep
      └─ scape.step(action, t)  ❌ .item() calls
  ↓
Return results: [{spec_id, agent_id, fitness, cycles, time, goal}, ...]
  ↓
Send to Erlang: "RESULT spec_id_1 agent_id_1 fitness_1 ..."
```

---

## What Works Well

1. ✅ **Template-based grouping** - Correctly groups agents by substrate structure
2. ✅ **Spec caching** - LRU cache with filesystem fallback
3. ✅ **Batched observations** - Pre-computes all timesteps
4. ✅ **Batched forward pass** - Single GPU operation for all agents
5. ✅ **Protocol** - Clean stdin/stdout communication with Erlang

---

## What Needs Fixing

1. ❌ **Sensor computation** - Still called per timestep (even though observations are pre-computed)
2. ❌ **Fitness computation** - Sequential per-agent, per-timestep with CPU calls
3. ❌ **Scape state** - Uses `.item()` to get scalars, updates state sequentially
4. ❌ **No vectorized trading** - Trading simulation is not batched

---

## CPU Call Analysis

### Current CPU Calls Per Agent Per Episode

```
For each agent:
  For each timestep (e.g., 2000 timesteps):
    sensor.sense() → scape.prices[t].item()  # 1 CPU call
    scape.step() → action.item()  # 1 CPU call
    scape.step() → price.item()  # 1 CPU call
    scape.step() → entry_price.item()  # 1 CPU call
    scape.step() → position.item()  # 1 CPU call
    (various other .item() calls in trading logic)
  
  scape.get_fitness() → balance.item()  # 1 CPU call
  scape.get_fitness() → unrealized_pnl.item()  # 1 CPU call

Total: ~4000+ CPU calls per agent per episode
```

### Proposed: Zero CPU Calls During Execution

```
For batch of agents:
  Pre-compute observations: [batch_size, timesteps, obs_dim]  # 0 CPU calls
  Batched forward: [batch_size, timesteps, action_dim]  # 0 CPU calls
  Batched fitness: [batch_size]  # 0 CPU calls (all on GPU)
  
  Extract results: [fitness.item() for fitness in batched_fitness]  # batch_size CPU calls (only at end)

Total: batch_size CPU calls (e.g., 8 calls instead of 8 * 4000 = 32,000 calls)
```

---

## Summary

**Your batching infrastructure is 70% complete:**

- ✅ Queue management
- ✅ Template grouping
- ✅ Spec loading
- ✅ Batched forward pass
- ❌ Batched fitness computation (needs vectorized trading simulation)
- ❌ GPU-native sensors (needs pre-computation)
- ❌ GPU-native scape (needs vectorized state management)

**The main blocker:** Trading simulation (`scape.step()`) is not vectorized and makes CPU calls per timestep.

**Solution:** Implement `BatchedFXScape` that operates on `[batch_size, timesteps]` tensors and computes fitness in a single GPU pass.



