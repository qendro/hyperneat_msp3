# GPU Timing Log Quick Guide

## Where
- Log file: `data/logs/Benchmarker/gpu_timing.log`
- Producers: Erlang `qlog:gpu_timing/1` and Python `gpu_runtime`/`batched_executor`

## Line Types (key fields)
- `GPU_PORT_SEND | spec_id=... agent=...` – Erlang sent EVAL to Python.
- `GPU_PORT_PENDING | spec_id=... sent_ms=...` – Pending map timestamp (for latency).
- `CMD_RECV | spec_id=... agent_id=... queue_len=...` – Python received command.
- `BATCH_START | size=... trigger=size|timeout|shutdown force=... queue_max_ms=...` – Python flush reason and max queue wait.
- `SPEC_CACHE_HIT/MISS`, `SPEC_LOAD` – Cache vs. filesystem load timing.
- `BATCH_BUILD | ... build_ms=...` – Batched executor init time.
- `INIT_TIMING | stack_ms=... sensors_ms=... scape_ms=... buffers_ms=... total_ms=...` – Decompose Python build time.
- `BATCH_EXEC_DONE | size=... exec_ms=...` – Per-batch execution time.
- `EPISODE_TIMING | sense_ms=... forward_ms=... act_ms=... exec_ms=...` – GPU work split by phase.
- `RESP_SENT | spec_id=... latency_ms=... exec_ms=...` – Python end-to-end (receive→respond).
- `GPU_PORT_RESULT | spec_id=... latency_ms=...` – Erlang port round-trip.
- `GPU_PORT_ERROR | ...` – Error path timing.

## How to read
1) Identify a `spec_id`/agent of interest; filter lines by that id.  
2) Queueing: `CMD_RECV` + `BATCH_START queue_max_ms` show wait before work.  
3) Build vs. work: `BATCH_BUILD`/`INIT_TIMING` vs. `BATCH_EXEC_DONE` and `EPISODE_TIMING`.  
4) End-to-end latency: `RESP_SENT latency_ms` (Python) and `GPU_PORT_RESULT latency_ms` (Erlang).  
5) Spec load overhead: `SPEC_CACHE_MISS` + `SPEC_LOAD` spikes indicate disk decode cost.

## Goal
- Pinpoint bottlenecks that extend cycle time from Erlang send to response: queue wait, spec load, Python build, or GPU execution phases.  
- Use the per-phase ms fields to decide where to optimize (e.g., increase batch size/timeout, warm cache, trim build, optimize sensors/forward pass).  
- After changes, re-run and compare the same metrics in this single log to confirm cycle-time improvements.
