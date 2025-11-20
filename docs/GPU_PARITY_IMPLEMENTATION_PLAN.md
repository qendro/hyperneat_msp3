# GPU HyperNEAT Parity Implementation Plan

Goals:
- Run full episodes on GPU (no CPU calls between timesteps).
- Match Erlang trading semantics (sensors, scape, actuators, fitness) while supporting batching.
- Keep modular construction: specs from Erlang define sensors/substrate/actuators/scape; GPU batches identical templates.

Decisions:
- Episode length comes from `scape_data.timesteps` (e.g., 800). Optional cap: `min(timesteps, tuning.max_attempts)`.
- Internal sensor `prev_pc` will mirror Erlang: percentage change from trade entry, not bar-to-bar.
- Action thresholds stay aligned with `functions:trinary/1` (≥0.33 long, ≤-0.33 short, else hold).
- Spread/units/fitness math must match Erlang `fx.erl` (balance + unrealized P&L; drawdown/end-of-window halts).

Implementation Steps
1) Episode driver (python/batched_executor.py, gpu_runtime.py)
   - Set `self.timesteps = spec.scape_data.timesteps` (or `min(...)` if cap needed).
   - Validate batch homogeneity (layer sizes, sensor/actuator layouts, timesteps); split batches if needed.
   - Keep per-template caches for stacked weights and price tensors to avoid CPU work between runs.

2) Scape parity (python/batched_scape.py)
   - Update `_update_trading_state` to close positions on change or reverse before opening the new side (match Erlang open/close order).
   - Compute `prev_pc` as change from entry price for agents in position; reset to 0 when flat; store per-agent GPU tensor.
   - Halt conditions on GPU: balance ≤ 100 or `t == timesteps-1` => mark goal/terminate flags for each agent.
   - Keep spread, leverage, buy_money, units = round((buy_money*leverage)/entry) exactly as Erlang.

3) Sensors (python/batched_sensors.py)
   - Price sensors already GPU-only; ensure windows respect scape timesteps length.
   - Internal sensor reads `position`, `entry_price`, `prev_pc` tensors directly; no CPU copies.
   - Normalize/shape checks to mirror Erlang PLI/PCI outputs.

4) Actuators/output pipeline
   - Keep tanh outputs, then apply trinary threshold on GPU.
   - Implement a GPU-side profit-check actuator (mirroring Erlang) that reports fitness/stop flags from scape tensors without CPU hops.
   - Support multiple actuators by writing to a per-actuator buffer and dispatching appropriately before scape.step.

5) Spec ingest & data
   - Ensure `gpu_spec_builder` sets `timesteps = start_index - end_index` and start/end indices passed through unchanged.
   - `spec_loader` must honor `scape_data.timesteps` and raise if price slice length mismatches; cache price tensors by `(pair, start, end, feature)`.
   - Keep weight matrix ordering (row-major from Erlang, reshape/transpose on GPU) unchanged.

6) Batching & scheduling
   - Python batching: keep timeout/size scheme but flush using the new timestep length.
   - MPS/CUDA device selection remains automatic; all per-timestep work stays on GPU.

7) Parity test mode (optional but recommended)
   - Add a debug path to run a single agent on GPU and log per-timestep position, entry, units, balance, unrealized, prev_pc, action to compare with Erlang CPU logs.
   - Use this to verify parity after each change before re-enabling batches.

8) Observability
   - Lightweight logging: batch size, device, episode steps, exec time; error logs on spec mismatches or tensor shape issues.
   - No CPU prints inside the timestep loop; log only at batch boundaries.

Milestones
- M1: Episode length & scape parity (timesteps, open/close, prev_pc, halts).
- M2: Internal sensor and profit-check actuator GPU equivalents wired into executor.
- M3: Batch validation/caching and parity test harness.
- M4: End-to-end run from Erlang with send_to_gpu=true reaching fitness parity against CPU runs.
