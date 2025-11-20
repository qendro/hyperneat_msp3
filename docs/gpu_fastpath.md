# GPU Fast Path Plan (Speed-First, No Fallbacks)

## Priorities
- Maximize timestep throughput on GPU (MPS/CUDA) with zero Python overhead during the episode loop.
- Keep Erlang port protocol, payload shapes, logging keys, and sense/act semantics unchanged.
- Favor precomputation and fusion over memory usage; no slow mode, no optional fallbacks.

## Invariants
- Inputs/outputs to/from Erlang remain identical (BATCH/RESULT strings, fitness scaling, goal flag semantics).
- Sensor ordering, VL sizes, activation (tanh), and trading rules stay the same.
- All per-episode work stays on device; CPU only at final fitness extraction.

## Key Shapes and Buffers
- `prices`: `[timesteps]` float32 on device.
- `pli_cache[t]`: `[vl]` float32; `pci_cache[t]`: `[vl]` float32; stored as `[timesteps, vl]` contiguous on device.
- `obs_buffer`: `[batch, obs_dim]` float32; `action_buffer`: `[batch, act_dim]` float32.
- Weights per layer: `[batch, to_dim, from_dim]` contiguous, transpose-friendly for `bmm`.
- Scape state: `position(int32)`, `entry_price(float32)`, `units(int32)`, `prev_pc(float32)`, `balance(float32)`, `realized_pnl(float32)`, `goal_flags(bool)` all `[batch]`.

## Detailed Implementation Tasks
### 1) Sensors (python/batched_sensors.py)
- Add `SensorBank` class:
  - Accepts sensor configs, `scape_data.prices`, device, batch_size, timesteps.
  - Preallocates `pli_cache` and `pci_cache` tensors sized `[timesteps, vl]` for each sensor; stores slice metadata (start/end offsets in obs vector).
  - PLI build: pad head once using first price, use `unfold` on prices → `[timesteps, window]`, L2 normalize vectorized, `contiguous()` and store.
  - PCI build: window with `unfold`, vectorized min/max normalize, bin indices via `(normalized*(v_res-1)).long()`, create heatmap using `one_hot` then reshape/flatten; store contiguous `[timesteps, vl]`.
  - Internal sensor: record target slice only; no cache (reads scape state each step).
- Replace `_sense_timestep` to:
  - For each cached sensor slice: `obs_buffer[:, start:end].copy_(cache[t].expand(batch_size, -1))`.
  - For internal slice: write `position`, `entry_price`, `prev_pc` directly from scape tensors (no new allocations).
- Ensure price source prefers `scape_data.prices` (already loaded); file loader only as init-time fallback if absent.

### 2) Forward Path (python/batched_executor.py, python/substrate.py)
- Add `BatchedForward` module:
  - Holds weight buffers registered as buffers; built from existing `_stack_weights` result.
  - Forward signature: `(activation) -> activation` using `torch.bmm` per layer and `torch.tanh`.
  - Script/compile once during executor init; run under `torch.no_grad()`.
- Enforce contiguous weight layout: during stacking, `.contiguous()` and, if faster, store an extra transposed view `[batch, from_dim, to_dim]` depending on chosen matmul.

### 3) Scape Step Fusion (python/batched_scape.py)
- Introduce a scripted/compiled `step` method doing in one pass:
  - trinary action decode (>=0.33 -> 1, <=-0.33 -> -1, else 0)
  - masks for close/keep/reverse/open using reused boolean buffers
  - single unrealized P&L compute; reuse for balance/realized/net-worth
  - close + reverse + open state updates in-place (position, entry_price, units, prev_pc)
  - update `goal_flags` based on net_worth<=100 or t==timesteps-1
- Hoist constants (`leverage`, `buy_money`, `spread`, `initial_balance`) as device buffers set in `__init__`.
- Preallocate scratch: masks, unrealized temp, binarized actions; reuse every step.

### 4) Episode Loop Fusion (python/batched_executor.py)
- Build a scripted/compiled function `_run_episode` that:
  - zeros `obs_buffer` slice-wise as needed, then fills from `SensorBank` caches + internal state
  - calls `BatchedForward` for actions
  - calls fused scape `step`
  - repeats for `timesteps` using a scripted `for` (no Python per-step)
- `execute_episode` responsibilities: reset scape, call `_run_episode`, sync device, copy fitness/goal to host, format results.

### 5) Buffering & Memory (all Python GPU modules)
- Preallocate once in executor init: `obs_buffer`, `action_buffer`, sensor caches, scape scratch (masks, temp unrealized, trinary actions), any heatmap workspace.
- Replace any per-step `torch.zeros`/`torch.where` allocations with in-place `zero_`, `copy_`, and masked assignments.
- Accept higher memory footprint; do not add guards or fallbacks.

### 6) Logging/Protocol (python/gpu_runtime.py, python/executor.py, python/batched_executor.py)
- Keep output strings identical (BATCH/RESULT, fitness*1000 scaling, goal lowercase bool).
- Preserve existing log keys: `INIT_TIMING`, `EPISODE_TIMING`, `BATCH_*`, `RESP_SENT`.
- Extend `INIT_TIMING` with sensor cache build and compile times; extend `EPISODE_TIMING` to report fused loop segments if cheap to measure (device sync once).

### 7) Bench/Probe (optional, isolated)
- Add `python/benchmarks/fastpath_probe.py` (standalone, deletable) to time sense/forward/act segments on a sample spec/batch; never imported by runtime.

## Execution Order for the Implementer
1) Implement `SensorBank` + cache builds; swap `_sense_timestep` to cached copies + internal slice writes.  
2) Add `BatchedForward`, adjust weight stacking to produce contiguous buffers, wire scripted forward into executor.  
3) Fuse scape `step` into one scripted function with reusable masks/temp; remove redundant unrealized calls.  
4) Script/compile the full timestep loop `_run_episode`; ensure `execute_episode` only resets/runs/copies fitness.  
5) Update logging to include new timing fields; verify protocol strings unchanged.  
6) (Optional) Drop in the benchmark script under `python/benchmarks/`.  
