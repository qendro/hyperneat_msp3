# Python-Side Batching Implementation Plan

**Date:** 2025-01-18  
**Status:** Planning  
**Objective:** Move batching logic from Erlang to Python, eliminate sequential BUILD bottleneck, and simplify Erlang architecture

---

## Executive Summary

This plan outlines the migration from **Erlang-side batching** to **Python-side batching** for GPU agent evaluation. The current architecture suffers from a sequential BUILD bottleneck (5-7 seconds for 24 agents) and complex batching coordination in Erlang. The new architecture will:

1. **Eliminate BUILD bottleneck** by parallelizing spec building across all `exoself` processes
2. **Simplify Erlang** by removing batching coordination logic (~500 lines of code)
3. **Improve scalability** with non-blocking, async spec building
4. **Reduce port payload size** from 6.5MB compressed batches to ~64-byte spec ID strings
5. **Leverage Python's existing batching infrastructure** (BatchManager, BatchedFusedAgent)

The migration will delete `gpu_process_manager.erl`, simplify `exo_gpu_port.erl`, and add a lightweight `gpu_spec_storage.erl` module. Python will gain internal batching coordination while maintaining the existing batch execution logic.

---

## System Overview (Detailed - No Code)

### Current Architecture (Erlang-Side Batching)

**Flow:**
1. Multiple `exoself` processes spawn for different agents
2. Each `exoself` calls `gpu_process_manager:evaluate_agent(AgentId)` - **BLOCKING**
3. `gpu_process_manager` queues `AgentId` by template (substrate structure)
4. When batch flush triggers (timeout=100ms or size=25):
   - **SEQUENTIAL BOTTLENECK**: Builds specs one-by-one: `[gpu_agents:build_spec(A) || A <- AgentIds]`
   - Takes 5-7 seconds for 24 agents (this is the problem)
5. Encodes all specs into ETF format (~7.9MB uncompressed)
6. Compresses with zlib (~6.5MB compressed)
7. Sends to Python via port (blocks if Python busy)
8. Python receives, unpacks, loads specs, executes batch
9. Results flow back to Erlang, matched to AgentIds via RequestId

**Problems:**
- Sequential BUILD phase blocks entire batch
- Complex batching logic in Erlang (`gpu_process_manager` - 493 lines)
- Large port payloads (6.5MB compressed) cause blocking
- Template-based queueing adds complexity
- All agents wait for slowest spec build

### New Architecture (Python-Side Batching)

**Flow:**
1. Multiple `exoself` processes spawn for different agents
2. Each `exoself` spawns async spec building:
   - Backs up current weights to Mnesia (existing)
   - Builds spec asynchronously: `gpu_agents:build_spec(AgentId)` - **PARALLEL, NON-BLOCKING**
   - **Generates unique spec ID**: `{AgentId, Timestamp, Attempt, UniqueId}` where:
     - `AgentId`: Agent ID tuple (e.g., `{12345.678, agent}`)
     - `Timestamp`: `erlang:timestamp()` - microsecond precision `{MegaSecs, Secs, MicroSecs}`
     - `Attempt`: Evaluation attempt number from exoself state
     - `UniqueId`: `erlang:unique_integer([monotonic, positive])` - guaranteed unique integer
   - Converts spec ID to filesystem-safe string: `agent_{agent_timestamp}_eval_{megasecs}_{secs}_{microsecs}_att_{attempt}_uid_{unique_id}.erl`
   - Persists spec to ETS (RAM cache) and filesystem (disk backup)
   - Sends spec ID to Python via simple port interface - **NON-BLOCKING**
   - Stores spec ID → AgentId mapping for result matching
3. `exoself` waits for result (blocking wait only, other agents continue)
4. Python receives spec IDs as they arrive (simple line-based protocol)
5. Python queues spec IDs internally:
   - **Groups by template (substrate structure) - MANDATORY** (GPU requires same substrate dimensions for batching)
   - Batches by size (e.g., 8 agents) or timeout (e.g., 100ms)
   - Uses existing `BatchManager` and `BatchedFusedAgent` infrastructure
6. When batch flush triggers:
   - Retrieves specs from storage by spec IDs (cached in RAM, disk fallback)
   - Executes batch on GPU (existing logic)
   - Sends results back: `{spec_id, agent_id, fitness, cycles, time, goal}`
7. Erlang receives results, looks up AgentId by spec ID, replies to waiting `exoself`

**Benefits:**
- Parallel BUILD phase (all agents build specs simultaneously)
- Simple Erlang (just async build + storage + spec ID communication)
- Tiny port payloads (~64 bytes per spec ID vs 6.5MB per batch)
- No blocking during spec building (async spawn)
- Backpressure protection: Prevents overwhelming Python with requests (max queue size)
- Python handles all batching complexity (natural fit)

### Key Architectural Changes

**Erlang Side:**
- **Removed**: `gpu_process_manager` - entire batching coordinator module
- **Simplified**: `exo_gpu_port` → simple spec ID sender/receiver (no encoding/compression)
- **Added**: `gpu_spec_storage` - ETS + filesystem persistence for specs
- **Modified**: `exoself` - async spec building instead of blocking call
- **Modified**: `gpu_agents` - remove batch coordination, keep `build_spec/1` only

**Python Side:**
- **Added**: Spec ID queue management (`SpecIdQueue` class)
- **Added**: Spec retrieval from storage (with LRU cache)
- **Added**: Simple line-based protocol handler for spec IDs
- **Enhanced**: Existing `BatchManager` to handle spec ID-based batch creation
- **Unchanged**: Core batch execution logic (`BatchedFusedAgent.execute_batch()`)

### Data Flow Comparison

**Current (Erlang Batching):**
```
exoself_1 → [BLOCK] → gpu_process_manager → queue → [BUILD SEQ] → encode → compress → send(6.5MB) → Python
exoself_2 → [BLOCK] → gpu_process_manager → queue → [BUILD SEQ] → encode → compress → send(6.5MB) → Python
exoself_3 → [BLOCK] → gpu_process_manager → queue → [BUILD SEQ] → encode → compress → send(6.5MB) → Python
```

**New (Python Batching):**
```
exoself_1 → [ASYNC BUILD] → persist → send_spec_id(64B) → Python → [BATCH INTERNALLY] → execute → result
exoself_2 → [ASYNC BUILD] → persist → send_spec_id(64B) → Python → [BATCH INTERNALLY] → execute → result
exoself_3 → [ASYNC BUILD] → persist → send_spec_id(64B) → Python → [BATCH INTERNALLY] → execute → result
```

### Storage Architecture

**Spec Storage:**
- **ETS Table**: Fast RAM cache (`gpu_spec_cache`) with spec ID as key, spec as value
- **Filesystem**: Persistent backup (`data/gpu_specs/{spec_id}.erl`) - ETF binary format
- **Spec ID Generation**: `{AgentId, Timestamp, Attempt, UniqueId}` tuple where:
  - `AgentId`: Agent ID tuple (e.g., `{1234567.890, agent}`)
  - `Timestamp`: `erlang:timestamp()` returns `{MegaSecs, Secs, MicroSecs}` - **microsecond precision**
  - `Attempt`: Evaluation attempt number from exoself state (increments per evaluation)
  - `UniqueId`: `erlang:unique_integer([monotonic, positive])` - **guaranteed unique integer** (monotonic, positive)
- **Filesystem Naming**: Convert tuple to string format: `agent_{agent_timestamp}_eval_{mega}_{sec}_{micro}_att_{attempt}_uid_{unique_id}.erl`
  - Example: `agent_1234567.890_eval_1704067200_123_456789_att_3_uid_123456789.erl`
- **Uniqueness**: AgentId + microsecond timestamp + attempt + unique_integer guarantees uniqueness per evaluation
- **Cleanup**: TTL-based removal of old specs (configurable, default 1 hour)

**Spec ID Benefits:**
- **Zero computation overhead**: Just tuple creation + timestamp (nanoseconds)
- **No hashing needed**: Direct tuple creation, no serialization/hashing required
- **Human-readable**: Spec IDs contain agent ID, timestamp, and attempt number
- **Guaranteed uniqueness**: Microsecond precision + attempt number + `erlang:unique_integer([monotonic, positive])` ensures no collisions
- **Simple lookup**: Direct tuple match in ETS, simple string match in filesystem

**Spec Size Breakdown:**
- **Weight Matrices**: Dominant component (1.4-18 MB for typical configurations)
  - Input→Hidden layer: `(sensor_input_dim × hidden_dim)` weights
  - Hidden→Output layer: `(hidden_dim × output_dim)` weights
  - Each weight = 4 bytes (float32)
- **Metadata**: ~75 KB (sensors, actuators, substrate config, neuron metadata, scape config)
- **Scape Data**: Only CONFIG included (not actual prices - Python loads those separately)

**Python Access:**
- Reads specs directly from filesystem (shared directory)
- Uses LRU cache to avoid repeated file I/O
- Decodes ETF format using existing `decode_etf()` function

### Communication Protocol

**Erlang → Python:**
- **Format**: Simple line-based text protocol
- **Message**: `EVAL <spec_id_string> <agent_id>\n`
- **Example**: `EVAL agent_1234567.890_eval_1704067200_123_456789_att_3_uid_123456789.erl {1234567.890,agent}\n`
- **No encoding/compression**: Just spec ID string + AgentId tuple string
- **Non-blocking**: Uses `port_command(Port, Data, [nosuspend])`
- **Backpressure**: Tracks Python queue size, blocks requests when at capacity (default max 1000)
- **Flow Control**: Queues blocked requests, automatically sends when capacity available

**Python → Erlang:**
- **Format**: Line-based text protocol (existing)
- **Message**: `RESULT <spec_id> <agent_id> <fitness> <cycles> <time> <goal>\n`
- **Example**: `RESULT agent_1234567.890_eval_1704067200_123_456789_att_3_uid_123456789.erl {1234567.890,agent} 2347 800 19530 false\n`
- **Result Matching**: Erlang looks up AgentId by spec ID from `pending_evaluations` ETS table

### Error Handling

**Simple Retry Pattern:**
All GPU/Python failures trigger automatic retry message to `exoself`. Keep it simple:

**GPU/Python Execution Failures:**
- Python reports `ERROR <spec_id> <agent_id> <error_type> <error_message>\n`
- Error types: `gpu_failed`, `python_crashed`, `spec_not_found`, `batch_failed`
- Erlang receives error, sends `{retry, SpecId}` message back to waiting `exoself`
- `exoself` handles retry by rebuilding spec and resubmitting (simple loop)
- Max retries: 3 attempts (configurable), then fails with penalty fitness

**Spec Build Failures:**
- Handled in async spawn (doesn't crash `exoself`)
- Error logged, `exoself` receives `{error, spec_build_failed}`
- Agent evaluation fails gracefully (penalty fitness or retry)

**Python Process Crashes:**
- Port exit detected via `'EXIT'` message
- All pending evaluations receive `{retry, SpecId}` messages
- Port automatically restarted, retry happens automatically

**Missing Specs:**
- Python reports `ERROR <spec_id> <agent_id> spec_not_found <spec_id>\n`
- Erlang sends `{retry, SpecId}` to `exoself`, spec is rebuilt and resubmitted

**Timeout Handling:**
- Configurable timeout per agent (e.g., 2 minutes)
- Erlang waits with `receive ... after Timeout`
- On timeout: sends `{retry, SpecId}` to `exoself` (up to max retries), then fails with timeout error

**Error Message Format (Python → Erlang):**
- `ERROR <spec_id> <agent_id> <error_type> <error_message>\n`
- Example: `ERROR agent_1234567.890_eval_1704067200_123_456789_att_3_uid_123456789.erl {1234567.890,agent} gpu_failed CUDA out of memory\n`

---

## Implementation Phases

### Phase 1: Foundation - Spec Storage (Days 1-2)

**Objective:** Create storage infrastructure without changing evaluation flow

**Erlang Tasks:**
1. Create `gpu_spec_storage.erl` module:
   - `persist_spec(SpecId, Spec)` → stores spec to ETS + filesystem using spec ID
   - `retrieve_spec(SpecId)` → reads from ETS cache or filesystem fallback
   - `spec_id_to_string(SpecId)` → converts `{AgentId, Timestamp, Attempt, UniqueId}` tuple to filesystem-safe string
   - `spec_file_path(SpecId)` → generates file path from spec ID string
   - `cleanup_old_specs(TTLSeconds)` → removes old specs from cache and disk

2. Initialize storage in system startup:
   - Create ETS table `gpu_spec_cache` (named, public)
   - Create directory `data/gpu_specs/` if missing
   - Register cleanup process (periodic TTL-based cleanup)

3. **Testing:**
   - Unit tests: spec ID generation, persistence, retrieval
   - Verify ETS caching works
   - Verify filesystem persistence works
   - Test cleanup logic

**Validation:**
- Can persist and retrieve specs correctly
- Spec IDs are unique per evaluation (AgentId + timestamp + attempt + unique_integer)
- Filesystem structure is correct
- Cleanup removes old specs

**No Breaking Changes:** Existing evaluation flow unchanged

---

### Phase 2: Async Spec Building in Exoself (Days 3-4)

**Objective:** Make `exoself` build specs asynchronously and persist them

**Erlang Tasks:**
1. Modify `exoself:loop(gt)`:
   - Remove blocking `gpu_agents:evaluate_agent(AgentId)` call
   - Add async spec building with `spawn(fun() -> ... end)`
   - Generate spec ID: `SpecId = {AgentId, erlang:timestamp(), Attempt, erlang:unique_integer([monotonic, positive])}`
   - Persist spec: `gpu_spec_storage:persist_spec(SpecId, Spec)`
   - Store spec ID → AgentId mapping for result matching
   - Send spec ID to Python (placeholder for now - simple logging)
   - Handle retry messages: On `{retry, SpecId}`, rebuild spec and resubmit (simple loop, max 3 retries)
   - Track retry count in exoself state, fail with penalty fitness after max retries

2. Create simple result receiver:
   - New `simple_gpu_result_receiver` gen_server or process
   - Receives results from Python (spec ID → fitness mapping)
   - Receives errors from Python: `ERROR <spec_id> <agent_id> <error_type> <error_message>`
   - On error: sends `{retry, SpecId}` message to waiting `exoself` (up to max retries)
   - On success: looks up AgentId by spec ID, sends reply to waiting `exoself`

3. **Code Cleanup:**
   - Remove unused functions in `gpu_agents.erl` related to batching
   - Keep `build_spec/1` and `build_agent_spec/1` only
   - Remove `evaluate_agent/1` (replaced by async pattern)

4. **Testing:**
   - Verify async spec building works (parallel builds)
   - Verify specs are persisted correctly
   - Verify spec ID mapping storage/retrieval
   - Measure BUILD time improvement (should be parallel now)

**Validation:**
- Specs build in parallel (timing logs show concurrent builds)
- All specs are persisted with unique spec IDs
- Spec ID → AgentId mapping works
- No blocking in `exoself` during spec building

**Breaking Changes:** None yet - Python still uses old protocol

---

### Phase 3: Simple Port Interface (Days 5-6)

**Objective:** Replace complex port protocol with simple spec ID-based communication

**Erlang Tasks:**
1. Create `simple_gpu_port.erl`:
   - `start()` → spawns persistent Python process with flow control state, returns Port
   - State record: `#state{port, python_queue_size, max_queue_size, blocked_queue, pending_requests}`
   - `send_spec_id(Port, SpecId, AgentId)` → sends `EVAL <spec_id> <agent_id>\n` with backpressure:
     - Increments `python_queue_size` before sending
     - If `python_queue_size >= max_queue_size`: queues request in `blocked_queue`, doesn't send
     - If under limit: sends immediately via `port_command/3` with `[nosuspend]`
   - `handle_result/2` → decrements `python_queue_size` on receive:
     - Processes blocked queue if capacity available (`python_queue_size < max_queue_size`)
     - Sends queued requests until queue empty or at capacity again
   - `wait_for_result(Port, SpecId, Timeout)` → receives result, parses spec ID → fitness
   - Handles port crashes/restarts (resets queue state on restart)

2. Replace `exo_gpu_port` usage:
   - Update `exoself` to use `simple_gpu_port:send_spec_id/3`
   - Remove encoding/compression logic (no longer needed)
   - Simplify protocol to line-based text

3. **Testing:**
   - Verify spec ID sending works
   - Verify result receiving works
   - Test backpressure: Send 1000+ requests rapidly, verify blocking at max_queue_size
   - Test unblocking: Verify blocked requests are sent when queue size decreases
   - Test non-blocking behavior (Python busy scenarios)
   - Test port crash recovery (queue state reset)

**Python Tasks:**
1. Add spec ID receiver to `gpu_runtime.py`:
   - Parse `EVAL <spec_id> <agent_id>` messages
   - Queue spec IDs for batching
   - Send results back: `RESULT <spec_id> <agent_id> <fitness> <cycles> <time> <goal>`
   - Send errors back: `ERROR <spec_id> <agent_id> <error_type> <error_message>` on any failure

2. **Testing:**
   - Verify spec ID parsing works
   - Verify result formatting works
   - Test with mock Erlang sender

**Validation:**
- Spec ID-based communication works
- Results flow back correctly
- Non-blocking sends prevent Erlang blocking

**Breaking Changes:** Protocol change - need coordinated Erlang/Python deployment

---

### Phase 4: Python Batching Logic (Days 7-8)

**Objective:** Implement batching coordination in Python

**Python Tasks:**
1. Create `SpecIdQueue` class:
   - Queues incoming spec IDs
   - **Groups by template (substrate structure) - MANDATORY** (GPU requires same substrate dimensions for batching)
   - Flush triggers: batch_size (e.g., 8) or timeout (e.g., 100ms)
   - Returns list of spec IDs for batch execution

2. Create `SpecCache` class:
   - LRU cache for specs (spec ID → AgentSpec)
   - Loads from filesystem on cache miss
   - Configurable max_size (e.g., 1000 specs)

3. Enhance `BatchManager`:
   - `execute_batch_from_spec_ids(spec_ids)` → retrieves specs, executes batch
   - Reuses existing `BatchedFusedAgent` logic
   - Formats results with spec IDs for Erlang
   - On GPU/Python failure: sends `ERROR <spec_id> <agent_id> <error_type> <error_message>` for each failed spec
   - Error types: `gpu_failed`, `python_crashed`, `spec_not_found`, `batch_failed`

4. Modify `GPURuntime.main_loop()`:
   - Receive spec IDs via stdin (line-based protocol)
   - Add to `SpecIdQueue`
   - Flush batches automatically
   - Send results via stdout

5. **Testing:**
   - Test spec ID queueing logic
   - Test spec retrieval and caching
   - Test batch execution with spec ID-based specs
   - Test result formatting
   - Measure batching performance

**Validation:**
- Batches are formed correctly (size/timeout triggers)
- Spec retrieval works (cache hit/miss scenarios)
- Batch execution produces correct results
- Results are formatted correctly for Erlang

**Breaking Changes:** None - Erlang already sends spec IDs in Phase 3

---

### Phase 5: Integration & Cleanup (Days 9-10)

**Objective:** Complete integration, remove old code, optimize

**Erlang Tasks:**
1. **Delete Modules:**
   - Delete `gpu_process_manager.erl` entirely (493 lines)
   - Remove batch coordination functions from `gpu_agents.erl`
   - Simplify `exo_gpu_port.erl` (can delete if fully replaced)

2. **Code Cleanup:**
   - Remove all references to `gpu_process_manager` from codebase
   - Remove `evaluate_agent/1` from `gpu_agents.erl` (replaced by async pattern)
   - Remove `start_agents/2`, `start_agents/3`, `batch_evaluate_agents/1` from `gpu_agents.erl`
   - Remove `execute_on_gpu/4`, `execute_batch_on_port/3` from `gpu_agents.erl`
   - Clean up unused exports and imports

3. **Update Configuration:**
   - Remove `gpu_batch_size()`, `gpu_batch_timeout()`, `gpu_batch_min_size()` from `config.erl`
   - Add `gpu_max_queue_size() -> 1000.` to `config.erl` (backpressure limit)
   - Move batch configuration to Python side (config file or environment variables)

4. **Update Documentation:**
   - Update `erlang/README.md` with new architecture
   - Document new modules (`gpu_spec_storage`, `simple_gpu_port`)
   - Remove documentation for deleted modules

5. **Error Handling Improvements:**
   - Add comprehensive error handling for spec build failures
   - Add timeout handling for result waiting
   - Add cleanup for orphaned pending evaluations

**Python Tasks:**
1. **Configuration:**
   - Add batch configuration (batch_size, timeout, cache_size)
   - Add storage directory configuration
   - Add TTL configuration for spec cleanup

2. **Optimization:**
   - Tune batch size based on performance testing
   - Optimize spec cache size based on memory usage
   - Add profiling/timing for batch operations

3. **Testing:**
   - End-to-end integration tests
   - Performance comparison (before/after)
   - Stress testing (many concurrent agents)

**Validation:**
- All old code removed
- System works end-to-end
- Performance meets targets (BUILD < 1s for 24 agents parallel)
- No regressions in functionality

**Breaking Changes:** Complete - old batching system removed

---

### Phase 6: Performance Tuning & Production Hardening (Days 11-12)

**Objective:** Optimize performance and harden for production

**Tasks:**
1. **Performance Profiling:**
   - Profile async spec building (verify parallelization)
   - Profile Python batching logic (optimize hot paths)
   - Profile spec retrieval (cache hit rates)
   - Identify and fix bottlenecks

2. **Memory Management:**
   - Monitor ETS cache size
   - Monitor Python spec cache size
   - Implement memory pressure handling
   - Tune cleanup TTL based on usage patterns

3. **Error Recovery:**
   - Handle disk full scenarios
   - Handle corrupt spec files
   - Handle spec ID collisions (theoretical - microsecond timestamp + attempt should prevent)
   - Add retry logic for transient failures

4. **Monitoring & Logging:**
   - Add detailed timing logs for new architecture
   - Track spec cache hit rates
   - Track batch formation metrics
   - Monitor port communication health

5. **Documentation:**
   - Update `GPU_BATCHING_PERFORMANCE_ANALYSIS.md` with new metrics
   - Document performance improvements
   - Create troubleshooting guide

**Validation:**
- Performance targets met (BUILD: < 1s parallel, PROCESS: ~20s)
- System handles errors gracefully
- Monitoring provides useful insights
- Production-ready stability

---

## Code Deletion Checklist

### Modules to Delete Entirely:
- ❌ `erlang/gpu_process_manager.erl` (493 lines) - batching coordinator
- ❌ `erlang/gpu_process_manager_test_DELETE.erl` (if exists) - related tests

### Functions to Remove from Existing Modules:

**`gpu_agents.erl`:**
- ❌ `start_agents/2` - batch coordinator entry point
- ❌ `start_agents/3` - batch coordinator with options
- ❌ `batch_evaluate_agents/3` - batch coordinator process
- ❌ `execute_on_gpu/4` - GPU execution coordinator
- ❌ `execute_batch_on_port/3` - port batch execution
- ❌ `evaluate_agent/1` - replaced by async pattern in exoself
- ❌ `execute_spec/1` - replaced by simple port interface
- ❌ `process_gpu_results/4` - batch result processing
- ❌ `process_agent_result_with_fitness/4` - batch result handler
- ❌ `log_batch_specs/1` - batch logging
- ✅ Keep: `build_spec/1`, `build_agent_spec/1`, `harvest_and_save_weights/1`, weight harvesting helpers

**`exo_gpu_port.erl`:**
- ❌ `send_spec/2` - complex ETF encoding/compression
- ❌ `await_eval/1` - complex result parsing
- ❌ `send_batch_request/3` (if exists) - batch protocol
- ✅ Keep: `start/0`, `stop/1` (or replace with simple_gpu_port)
- ✅ Consider: Delete entire module if fully replaced by `simple_gpu_port.erl`

**`config.erl`:**
- ❌ `gpu_batch_size/0` - move to Python config
- ❌ `gpu_batch_timeout/0` - move to Python config
- ❌ `gpu_batch_min_size/0` - move to Python config

### Imports/Exports to Clean:
- Remove `gpu_process_manager` from all imports
- Remove `gpu_process_manager:evaluate_agent/1` calls
- Update `gpu_agents` exports list
- Clean up unused helper functions

---

## New Modules to Create

### `gpu_spec_storage.erl`
**Purpose:** Persist and retrieve agent specs by spec ID

**Exports:**
- `init/0` - Initialize storage (ETS table, directory)
- `persist_spec/2` - Store spec to ETS + filesystem using spec ID
- `retrieve_spec/1` - Retrieve spec by spec ID (ETS cache or filesystem)
- `cleanup_old_specs/1` - Remove old specs based on TTL
- `spec_id_to_string/1` - Convert spec ID tuple to filesystem-safe string
- `spec_file_path/1` - Generate file path from spec ID string

**Size:** ~150-200 lines

### `simple_gpu_port.erl`
**Purpose:** Simple spec ID-based communication with Python with backpressure flow control

**State Record:**
```erlang
-record(state, {
    port,
    python_queue_size = 0,
    max_queue_size = 1000,
    blocked_queue = queue:new(),
    pending_requests = #{}
}).
```

**Flow Control (Backpressure):**
- **Increment on send**: `python_queue_size = State#state.python_queue_size + 1`
- **Decrement on receive**: `python_queue_size = State#state.python_queue_size - 1`
- **Block if at capacity**: 
  ```erlang
  case State#state.python_queue_size >= State#state.max_queue_size of
      true -> queue_request(Request, State);  % Queue in blocked_queue
      false -> send_to_python(Request, State)  % Send immediately
  end
  ```
- **Unblock when capacity available**: On result receive, if `python_queue_size < max_queue_size`, process blocked queue until empty or at capacity again

**Exports:**
- `start/0` - Start persistent Python process with flow control, return Port
- `stop/1` - Stop Python process
- `send_spec_id/3` - Send spec ID to Python (non-blocking, respects queue limits)
- `wait_for_result/3` - Wait for result from Python (with timeout)
- Internal: `handle_result/2` - Decrements queue size, processes blocked queue if capacity available

**Size:** ~150-200 lines

### `simple_gpu_result_receiver.erl` (Optional - can be part of simple_gpu_port)
**Purpose:** Receive and route results from Python

**Exports:**
- `start/0` - Start result receiver process
- `register_pending/3` - Register spec ID → AgentId → From mapping
- `handle_result/2` - Process result from Python, reply to exoself

**Size:** ~80-100 lines

---

## Testing Strategy

### Phase 1 Testing:
- Unit tests for spec ID generation (unique per evaluation)
- Unit tests for persistence/retrieval (ETS + filesystem)
- Integration test: persist → retrieve → verify spec matches

### Phase 2 Testing:
- Verify async spec building (multiple exoself processes)
- Measure BUILD time improvement (should be ~parallel)
- Verify spec ID mapping storage/retrieval
- Test error handling (spec build failures)

### Phase 3 Testing:
- Protocol compatibility (Erlang → Python → Erlang)
- Non-blocking send behavior (Python busy scenarios)
- Port crash recovery
- Result matching accuracy

### Phase 4 Testing:
- Spec ID queueing logic (size/timeout triggers)
- Spec retrieval and caching (hit/miss rates)
- Batch execution correctness (results match)
- Performance: batch formation time, execution time

### Phase 5 Testing:
- End-to-end integration (full evaluation cycle)
- Performance comparison (before/after metrics)
- Concurrent agent evaluation (stress test)
- Error scenarios (crashes, timeouts, missing specs)

### Phase 6 Testing:
- Production workload simulation
- Memory pressure testing
- Long-running stability (memory leaks, resource cleanup)
- Performance regression testing

---

## Rollback Plan

If issues arise, rollback steps:

1. **Phase 1-2:** No rollback needed (additive only, doesn't affect evaluation)
2. **Phase 3:** Revert to old `exo_gpu_port` protocol (keep both versions temporarily)
3. **Phase 4:** Revert Python to old batch receiving logic
4. **Phase 5:** Restore `gpu_process_manager.erl` from git history
5. **Complete Rollback:** Revert entire branch, restore old architecture

**Safety Measures:**
- Keep old code in git history (never force-push)
- Feature flag: `config:use_python_batching() -> true/false`
- Gradual rollout: Test with subset of agents first

---

## Success Metrics

### Performance Targets:
- **BUILD Phase:** < 1 second for 24 agents (parallel) vs current 5-7 seconds (sequential)
- **Port Payload:** ~64 bytes per agent vs current 6.5MB per batch (99% reduction)
- **Blocking Time:** Zero blocking on spec building vs current 5-7s blocking
- **Total Pipeline:** < 22 seconds per batch (down from 35-46 seconds)

### Code Metrics:
- **Lines Removed:** ~500 lines (gpu_process_manager + unused functions)
- **Lines Added:** ~350 lines (gpu_spec_storage + simple_gpu_port)
- **Net Reduction:** ~150 lines + simpler architecture
- **Modules Deleted:** 1 major module (gpu_process_manager)

### Quality Metrics:
- All existing tests pass
- No performance regressions
- Error handling improved (async failures don't crash system)
- Code complexity reduced (cyclomatic complexity down)

---

## Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| **Spec ID collisions** | Extremely Low (wrong agent evaluated) | Microsecond timestamp + attempt number + `erlang:unique_integer([monotonic, positive])` ensures uniqueness; include agent_id in lookup as validation |
| **Python port crashes** | Medium (agents stuck waiting) | Port monitoring, automatic restart, timeout handling |
| **Disk space exhaustion** | Medium (spec persistence fails) | TTL cleanup, disk usage monitoring, cleanup process |
| **Spec retrieval latency** | Low (cache miss = file I/O) | LRU cache, async file writes, consider subdirectories if >10K files |
| **Result matching errors** | Medium (wrong fitness assigned) | Spec ID validation, AgentId cross-check, error logging |
| **Protocol compatibility** | High (Erlang/Python mismatch) | Version negotiation, protocol version field, gradual rollout |
| **Performance regression** | Medium (slower than current) | Extensive benchmarking, performance profiling, rollback plan |

---

## Dependencies

### Erlang Dependencies:
- ✅ No additional dependencies needed (uses standard `erlang:timestamp()`)
- ✅ `zlib` module (optional - only if keeping compression for storage) - standard library
- ✅ `file` module - standard library
- ✅ `ets` module - standard library

### Python Dependencies:
- ✅ Existing: `torch`, `numpy`, ETF decoder
- ✅ New: None (all functionality uses existing infrastructure)

### External Dependencies:
- ✅ Shared filesystem between Erlang and Python (`data/gpu_specs/`)
- ✅ Persistent port to Python (same as current architecture)

---

## Timeline Summary

| Phase | Duration | Key Deliverables |
|-------|----------|------------------|
| **Phase 1: Foundation** | 2 days | Spec storage module, persistence working |
| **Phase 2: Async Building** | 2 days | Exoself async spec building, parallel builds |
| **Phase 3: Simple Port** | 2 days | Spec ID-based communication protocol |
| **Phase 4: Python Batching** | 2 days | Internal batching logic, queue management |
| **Phase 5: Integration** | 2 days | Code cleanup, module deletion, integration |
| **Phase 6: Optimization** | 2 days | Performance tuning, production hardening |
| **Total** | **12 days** | Complete migration with testing |

---

## Post-Implementation Benefits

After completion, the system will have:

1. **Eliminated BUILD bottleneck:** Parallel spec building (5-7s → <1s for 24 agents)
2. **Simplified Erlang:** ~500 lines of complex batching code removed
3. **Better scalability:** Non-blocking architecture allows unlimited concurrent agents
4. **Reduced memory:** Tiny port payloads (64B vs 6.5MB)
5. **Natural batching location:** Python handles what it does best (GPU coordination)
6. **Maintainability:** Clear separation of concerns (Erlang: spec building, Python: batching/execution)
7. **Performance:** 20-30% faster total pipeline time
8. **Flexibility:** Python can optimize batching strategies without Erlang changes

---

## Open Questions

1. **Template-based batching:** **MANDATORY** - Python MUST group by template (substrate structure) because GPU batching requires identical substrate dimensions. Cannot batch agents with different substrate configurations together.

2. **Result protocol:** Should results include spec_id or agent_id? (Recommendation: Both - spec_id for lookup, agent_id for validation)

3. **Cleanup strategy:** TTL-based (time) or LRU-based (usage)? (Recommendation: TTL-based for filesystem, LRU for Python cache)

4. **Storage format:** Keep ETF binary or switch to JSON/Pickle? (Recommendation: Keep ETF - works now, Python already has decoder)

5. **Monitoring:** What metrics to track? (Recommendation: BUILD time, cache hit rate, batch size distribution, port health)

---

**Document Version:** 1.0  
**Last Updated:** 2025-01-18  
**Author:** Implementation Plan  
**Status:** Ready for Review

