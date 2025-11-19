# GPU Batching Performance Analysis

**Date:** 2025-11-18  
**Analysis Type:** Timing Log Analysis  
**Test Configurations:** 5 agents and 25 agents per batch

## Executive Summary

This analysis examined timing logs from two benchmark runs to identify bottlenecks in the GPU batching pipeline. The primary finding is that **BUILD phase (Erlang spec preparation)** is the dominant bottleneck, especially with PCI sensor data, taking 5-7 seconds for large batches (20+ agents). Python processing is efficient once data arrives, but blocking occurs when Python cannot keep up with Erlang's send rate.

## Test Configurations

- **Run 1:** 5 agents, batch_size=5, timeout=100ms
- **Run 2:** 25 agents, batch_size=25, timeout=100ms
- **Episode Length:** 800 timesteps (cycles)
- **Sensor Type:** PCI (Price Change Indicator)

## Pipeline Stages

The GPU batching pipeline consists of the following stages:

1. **BUILD** (Erlang): Rebuild agent specs from AgentIds (fresh from database)
2. **ENCODE** (Erlang): Serialize specs to ETF format and compress with zlib
3. **SEND** (Erlang): Send compressed payload to Python via port
4. **UNPACK** (Python): Decompress and decode ETF payload
5. **LOAD** (Python): Build agent specs from raw data structures
6. **PROCESS** (Python): Execute batch on GPU (sensor collection + forward pass + fitness)

## Key Findings

### 1. Primary Bottleneck: BUILD Phase

**Finding:** The BUILD phase (Erlang spec preparation) is the dominant bottleneck, especially with PCI sensor data.

**Evidence:**
- **5 agents:** BUILD averages ~600ms per batch (range: 322-966ms)
- **25 agents:** BUILD spikes dramatically for large batches:
  - RequestId=2 (24 agents): **5,379ms**
  - RequestId=5 (23 agents): **4,920ms**
  - RequestId=8 (9 agents): **6,964ms**
  - RequestId=12 (9 agents): **7,523ms**

**Impact:** For a batch of 24 agents, BUILD time (5.4s) exceeds the entire Python processing time (4.7s = 0.7s UNPACK + 2.0s LOAD + 2.0s PROCESS).

**Root Cause:** The `gpu_agents:build_spec/1` function must rebuild complete agent specifications from the database, including sensor data preparation. With PCI sensors, this involves processing price data for each agent.

### 2. Python Processing Pipeline Efficiency

**Finding:** Python processing is efficient once data arrives, with reasonable scaling.

**Breakdown:**
- **UNPACK:** 30-754ms (scales with payload size)
  - Small batches (1-2 agents): 30-60ms
  - Large batches (23-24 agents): 700-754ms
- **LOAD:** 90-1,975ms (scales with batch size)
  - Small batches: 90-200ms
  - Large batches: 1,963-1,975ms
- **PROCESS:** 15-28 seconds (relatively stable regardless of batch size)
  - Small batches (1-2 agents): 15-22 seconds
  - Large batches (23-24 agents): 27-28 seconds

**Observation:** PROCESS time is relatively constant, suggesting the bottleneck is in the sequential timestep loop (800 iterations) rather than GPU computation.

### 3. Blocking Behavior in 25-Agent Run

**Finding:** Erlang port blocking occurs when Python cannot keep up with send rate.

**Evidence:** SEND times spike dramatically, indicating blocking:
- RequestId=5: SEND=**10,882ms** (blocked waiting for Python)
- RequestId=6: SEND=**17,587ms**
- RequestId=7: SEND=**29,301ms**
- RequestId=9: SEND=**12,768ms**
- RequestId=10: SEND=**22,027ms**
- RequestId=11: SEND=**23,230ms**

**Root Cause:** These are not actual send times. The `erlang:port_command/2` call blocks because Python is still processing previous batches. The port buffer is full, so Erlang waits for Python to consume data.

**Impact:** This creates a cascading delay where:
1. Erlang builds batch (5-7s)
2. Erlang tries to send but blocks (10-30s waiting)
3. Python finally processes (28s)
4. Total end-to-end time: 43-65 seconds per large batch

### 4. Batch Size Impact Analysis

| Batch Size | BUILD (avg) | ENCODE (avg) | UNPACK (avg) | LOAD (avg) | PROCESS (avg) | Total Pipeline |
|------------|-------------|-------------|--------------|------------|---------------|----------------|
| 1 agent    | ~300ms      | ~15ms       | ~30ms        | ~100ms     | ~18s          | ~19s           |
| 2-3 agents | ~400ms      | ~25ms       | ~60ms        | ~200ms     | ~18s          | ~19s           |
| 5 agents   | ~900ms      | ~80ms       | ~150ms       | ~450ms     | ~19s          | ~21s           |
| 9 agents   | ~7,000ms    | ~150ms      | ~280ms       | ~900ms     | ~21s          | ~29s           |
| 14 agents  | ~3,800ms    | ~220ms      | ~400ms       | ~1,250ms   | ~22s          | ~28s           |
| 23-24 agents| ~5,100ms   | ~500ms      | ~700ms       | ~1,970ms   | ~27s          | ~35s           |

**Key Observations:**
- BUILD time scales poorly with batch size (non-linear)
- ENCODE/UNPACK/LOAD scale roughly linearly
- PROCESS time is relatively constant (bottleneck in sequential timestep loop)
- Optimal batch size appears to be **5-9 agents** based on total pipeline time

### 5. What is PROCESS Time?

**Question:** What does the 15-28 second PROCESS time represent?

**Answer:** PROCESS time includes three components:

1. **Sensor Data Collection** (lines 215-226 in `gpu_runtime.py`):
   - Sequential loop through all 800 timesteps
   - For each timestep: calls `sensor.sense(t, self.scape, sensor_output)` for each sensor
   - This is **CPU-bound** and sequential (cannot be parallelized easily)

2. **Batched GPU Forward Pass** (line 231):
   - `self.substrate.forward_batch(obs_buffer, self.batched_weights)`
   - Processes all 800 timesteps for all agents in batch **in parallel** on GPU
   - This should be **fast** (<1 second typically)

3. **Fitness Computation** (lines 234-247):
   - Loop through each agent in batch
   - For each agent: execute trades and calculate fitness via `_compute_fitness()`
   - This is **CPU-bound**

**Why PROCESS is Relatively Constant:**
The 15-28 second PROCESS time is relatively stable regardless of batch size because:
- The bottleneck is the **sequential 800-timestep loop** for sensor collection
- GPU forward pass is fast and batched (all timesteps at once)
- Fitness computation per agent is relatively quick

**Hypothesis:** The sensor collection loop (800 iterations × sensor processing) dominates PROCESS time, not the GPU computation itself.

## Detailed Timestamp Analysis

### Example: RequestId=2 (24 agents, 25-agent run)

```
19:00:09.395 - BUILD starts (5,379ms to build 24 agent specs)
19:00:10.040 - ENCODE completes (637ms to serialize & compress 7.9MB → 6.5MB)
19:00:10.048 - SEND completes (2ms - sent to Python immediately)
19:00:25.418 - UNPACK completes (754ms - Python starts processing after delay)
19:00:27.382 - LOAD completes (1,963ms - builds 24 agent specs)
19:00:55.412 - PROCESS completes (28,029ms - GPU execution)
```

**Total End-to-End Time:** ~46 seconds
- BUILD: 5.4s (11.7%)
- ENCODE: 0.6s (1.3%)
- SEND: 0.002s (0.004%)
- UNPACK: 0.7s (1.5%)
- LOAD: 2.0s (4.3%)
- PROCESS: 28.0s (60.9%)

**Note:** There's a 15-second gap between SEND (10.048) and UNPACK start (25.418), indicating Python was busy processing RequestId=1.

### Example: RequestId=1 (5 agents, 5-agent run)

```
18:55:51.958 - BUILD starts (966ms)
18:55:52.040 - ENCODE completes (80ms)
18:55:52.043 - SEND completes (2ms)
18:55:52.198 - UNPACK completes (155ms)
18:55:52.641 - LOAD completes (442ms)
18:56:12.395 - PROCESS completes (19,753ms)
```

**Total End-to-End Time:** ~20.4 seconds
- BUILD: 0.97s (4.8%)
- ENCODE: 0.08s (0.4%)
- SEND: 0.002s (0.01%)
- UNPACK: 0.16s (0.8%)
- LOAD: 0.44s (2.2%)
- PROCESS: 19.8s (97.1%)

**Observation:** With smaller batches, PROCESS dominates (97% of time), but BUILD is still significant at ~1 second.

## Recommendations

### Priority 1: Optimize BUILD Phase (Highest Impact)

**Problem:** BUILD takes 5-7 seconds for large batches (20+ agents).

**Potential Solutions:**
1. **Profile `gpu_agents:build_spec/1`** to identify hotspots
   - Focus on sensor data preparation (PCI sensor processing)
   - Check database read operations
   - Look for redundant computations

2. **Cache Sensor Data Preparation**
   - If multiple agents share the same scape data, cache the prepared sensor data
   - Only rebuild when scape data changes

3. **Parallel Spec Building**
   - Build specs in parallel using `erlang:spawn` or `pmap`
   - For 24 agents, 4 parallel workers could reduce BUILD time from 5.4s to ~1.4s

4. **Optimize PCI Sensor Data Processing**
   - Pre-compute price windows if possible
   - Use more efficient data structures
   - Consider moving sensor data preparation to Python side

### Priority 2: Address Blocking SEND Times

**Problem:** Erlang blocks on port sends when Python is saturated.

**Potential Solutions:**
1. **Reduce Batch Size**
   - Current: 25 agents per batch causes 5-7s BUILD overhead
   - Recommended: **8 agents per batch** (sweet spot based on analysis)
   - Update `config:gpu_batch_size() -> 8`

2. **Implement Async/Non-Blocking Sends**
   - Use `erlang:port_command/3` with `[nosuspend]` option
   - Queue batches if port is busy
   - Return immediately and process asynchronously

3. **Increase Python Processing Capacity**
   - Multiple Python processes (if feasible)
   - Prefetch next batch while processing current
   - Optimize PROCESS phase to reduce Python saturation

### Priority 3: Optimize PROCESS Phase

**Problem:** PROCESS takes 15-28 seconds, likely dominated by sequential sensor loop.

**Potential Solutions:**
1. **Profile PROCESS Phase**
   - Add detailed timing logs inside `execute_batch()`:
     - Time in sensor collection loop
     - Time in GPU forward pass
     - Time in fitness computation
   - Identify which component dominates

2. **Optimize Sensor Collection**
   - Vectorize sensor operations if possible
   - Pre-allocate buffers
   - Consider moving sensor processing to GPU

3. **Optimize Fitness Computation**
   - Vectorize trade execution if possible
   - Cache intermediate calculations
   - Consider GPU-accelerated fitness computation

### Priority 4: Batch Size Tuning

**Recommendation:** Reduce batch size from 25 to **8 agents per batch**.

**Rationale:**
- BUILD time scales poorly (5-7s for 20+ agents vs ~1s for 5-8 agents)
- Smaller batches reduce blocking
- Better pipeline balance (BUILD ~1s, PROCESS ~20s)
- Total pipeline time: ~21s for 8 agents vs ~35s for 24 agents

**Configuration Change:**
```erlang
%% In config.erl
gpu_batch_size() -> 8.  % Changed from 25
```

## Conclusion

The GPU batching implementation is functional but has significant optimization opportunities. The primary bottleneck is the **BUILD phase** in Erlang, which takes 5-7 seconds for large batches due to sequential spec building and sensor data preparation. Python processing is efficient, but blocking occurs when Erlang sends faster than Python can process.

**Immediate Actions:**
1. Profile `gpu_agents:build_spec/1` to identify optimization targets
2. Reduce batch size to 8 agents per batch
3. Add detailed PROCESS phase timing to identify sensor loop bottleneck
4. Consider parallel spec building for large batches

**Expected Impact:**
- Reducing batch size to 8: ~30% reduction in BUILD time, eliminate blocking
- Optimizing BUILD phase: 50-70% reduction in BUILD time (target: <2s for 8 agents)
- Optimizing PROCESS phase: 20-40% reduction in PROCESS time (target: <15s)

**Total Pipeline Time Target:** <20 seconds per batch (down from 35-46 seconds for large batches)



