# GPU Fastpath Phase 2 – Comprehensive Implementation Plan

## Goal
Cut per‑episode runtime further (target: << current 13–18m per 1M timesteps on MPS) by eliminating per‑step Python overhead and tightening tensor work, while preserving Erlang protocol, sense/act semantics, and log expectations.

## Constraints / Compatibility
- Preserve Erlang↔Python protocol (EVAL/RESULT format) and agent expectations.
- Sense/act outputs must match current behavior (PLI/PCI/internal sensors; act logic).
- Keep logs single‑line and existing log points intact.
- One‑off benchmarks/tests go in a separate module for easy deletion.
- Code must stay concise, efficient, and clean.

## High‑Level Approach
1) Fuse the timestep loop into a scripted/compiled GPU function to remove per‑step Python dispatch.
2) Optionally process timesteps in chunks/stride (configurable) to reduce loop count.
3) Ensure all buffers and scratch tensors are reused; no per‑step allocations.
4) Keep sensor caches and fused act path; integrate them into the scripted loop.
5) Maintain correctness via a small verification harness (separate module).

## Modules to Touch
- `python/batched_executor.py`
- `python/batched_sensors.py`
- `python/batched_scape.py`
- (Optional) new temp benchmark/verify module under `python/delete/` or `python/tools/`.

## Detailed Steps

### 1) Scripted Episode Loop
- In `batched_executor.py`, create a fused callable (TorchScript if possible) that encapsulates:
  - Reading cached sensor slices for timestep t.
  - Forward pass (using existing `BatchedForward` or inlined matmuls).
  - Act/scape step (using fused `_fused_step` logic).
- Eliminate the Python `for t in range(self.timesteps)`; replace with a scripted loop over timesteps (or chunks, see below). Guard with a fallback to Python loop if scripting is unsupported on MPS.
- Ensure all buffers (`obs_buffer`, `action_buffer`, cached sensor tensors, scape state/scratch) are passed into the scripted function to avoid global lookups.

### 2) Chunked/Stride Processing (Configurable)
- Add config flags (e.g., `GPU_CHUNK_SIZE`, `GPU_TIME_STRIDE`) in `python/config.py`:
  - `chunk_size`: number of timesteps processed per scripted call (e.g., 1024/4096). Loop over chunks in Python but not per timestep.
  - `time_stride`: optional subsampling of timesteps (process every Nth step) **only if acceptable**; default = 1 to preserve behavior.
- Implement chunked processing in the scripted loop: iterate over `range(chunk_start, chunk_end)` inside the scripted function; outer Python loop only advances chunk_start.

### 3) SensorBank Integration
- Expose cached tensors and slice metadata in a script‑friendly form (e.g., plain tensors + list of slices).
- Precompute and store internal sensor slice start/end.
- In the scripted loop, fill `obs_buffer` by indexing cached tensors at t and broadcasting; avoid Python iteration over sensors.
- Ensure cached tensors are contiguous and on device; no per‑step allocations.

### 4) Act/Scape Integration
- Use the existing fused `_fused_step` logic from `BatchedFXScape` in a TorchScript‑friendly function.
- Reuse scratch buffers; no per‑step allocations.
- Keep spread/leverage constants as buffers or script constants.

### 5) Forward Path
- Keep `BatchedForward` scripted; ensure weights are contiguous buffers.
- Consider inlining forward into the scripted loop if it avoids Python dispatch entirely.

### 6) Logging / Telemetry
- Keep existing log points (`INIT_TIMING`, `BATCH_BUILD`, `BATCH_EXEC_DONE`, `EPISODE_TIMING`).
- Optionally add a temporary per‑batch “chunk progress” log (every X chunks) behind a debug flag; place in a deletable module.

### 7) Verification Harness (Separate Module)
- Add a temporary script (e.g., `python/delete/verify_fastpath.py`) that:
  - Runs a small deterministic spec (short timesteps) through old and new paths.
  - Compares obs/action/fitness to ensure outputs match within tolerance.
  - This file is for local verification only and can be deleted after validation.

### 8) Trade‑offs to Note
- TorchScript on MPS may fall back to eager; expect limited compile speedup vs CUDA. Chunking still reduces Python overhead.
- Large chunk_size increases memory (obs_buffer/action_buffer reuse mitigates most), but avoid allocating per‑chunk buffers.
- Stride reduces work but changes behavior; default stride=1 to preserve semantics.
- Debug logging can hurt perf; keep it minimal.

### 9) Implementation Order
1) Add config knobs (chunk_size, time_stride=1) to `python/config.py`.
2) Refactor `SensorBank` to expose caches/slices in a script‑friendly way (no Python loops in the hot path).
3) Refactor `BatchedFXScape` to provide a scriptable fused step callable.
4) Implement scripted fused loop in `batched_executor.py`, remove per‑timestep Python loop; add chunking.
5) Test on a short run; use verification harness to compare outputs.
6) Review logs to confirm `BATCH_EXEC_DONE` exec_ms drops; adjust chunk_size if needed.

### 10) Success Criteria
- `BATCH_EXEC_DONE exec_ms` significantly below current (~13–18 minutes for 1M timesteps on MPS), reflecting reduced Python overhead.
- No change in RESULT format or sense/act semantics.
- Minimal/no per‑step allocations; profiler shows fewer Python calls.
- Verification harness passes for short deterministic runs.
