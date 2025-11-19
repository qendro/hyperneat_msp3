# GPU Batching Implementation Guide
## Transparent Request Batching with Failure Handling

**Version:** 1.0  
**Date:** November 2025  
**Status:** Implementation Guide

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Core Design Principles](#core-design-principles)
4. [Implementation Components](#implementation-components)
5. [Failure Handling Strategy](#failure-handling-strategy)
6. [Step-by-Step Implementation](#step-by-step-implementation)
7. [Testing Strategy](#testing-strategy)
8. [Configuration](#configuration)
9. [Exoself Modifications](#exoself-modifications)

---

## Overview

This document describes the implementation of **transparent request batching** for GPU agent evaluations. The system accumulates individual agent evaluation requests, groups them by template (substrate structure), and sends them to Python in batches for parallel GPU execution.

### Key Features

- **Transparent Batching**: Exoself processes call `evaluate_agent/1` normally - batching is invisible
- **Template-Based Grouping**: Agents with same substrate structure are batched together
- **Automatic Flushing**: Batches are sent when size threshold or timeout is reached
- **Failure Handling**: Errors are returned to exoself, which handles retries (no spec storage needed)
- **Persistent Python Process**: Single Python process handles all evaluations

### Performance Goals

- **5-8× speedup** for batched agents (same template)
- **60% reduction** in total evaluation time (persistent process + compression)
- **99% memory reduction** (single process vs N processes)

---

## Architecture

### High-Level Flow

```
┌─────────────┐
│  ExoSelf_1  │──┐
└─────────────┘  │
                 │
┌─────────────┐  │    ┌──────────────────────┐
│  ExoSelf_2  │──┼───▶│ gpu_process_manager  │
└─────────────┘  │    │  (Batching Coordinator)│
                 │    └──────────────────────┘
┌─────────────┐  │              │
│  ExoSelf_3  │──┘              │
└─────────────┘                  │
                                 │
                    ┌────────────▼────────────┐
                    │  Batch Queue (by Template)│
                    │  - Template A: [A1, A2, A3]│
                    │  - Template B: [B1, B2]   │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │  Flush Logic            │
                    │  - Size >= batch_size?  │
                    │  - Timeout expired?     │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │  Python Process        │
                    │  (Persistent)          │
                    │  - Batch Execution     │
                    │  - Parallel GPU        │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │  Results Distribution  │
                    │  - Match to requests    │
                    │  - Reply to exoself     │
                    └─────────────────────────┘
```

### Component Responsibilities

1. **gpu_process_manager**: Batching coordinator
   - Accumulates requests in template-based queues
   - Flushes batches when thresholds met
   - Routes results back to waiting exoself processes
   - Handles Python process crashes

2. **exoself**: Agent evaluation coordinator
   - Calls `gpu_agents:evaluate_agent(AgentId)` for each attempt
   - Handles retries on transient failures
   - No knowledge of batching (transparent)

3. **Python gpu_runtime**: Batch executor
   - Receives batch requests
   - Validates template consistency
   - Executes agents in parallel on GPU
   - Returns batch results

---

## Core Design Principles

### 1. No Spec Storage Required

**Key Insight**: Specs are built dynamically from `AgentId` by reading the genotype database.

```erlang
%% Spec is always rebuilt from AgentId
build_spec(AgentId) ->
    Agent = genotype:dirty_read({agent, AgentId}),
    Substrate = genotype:dirty_read({substrate, Agent#agent.substrate_id}),
    %% ... build spec from database records
    Spec.
```

**Implications**:
- ✅ No need to store specs in `gpu_process_manager` state
- ✅ On retry, spec is rebuilt with current weights (correct after memetic tuning)
- ✅ Only need to store `AgentId` for retries
- ✅ Memory efficient

### 2. Template-Based Grouping

Agents are grouped by substrate structure (densities + linkform):

```erlang
get_agent_template(AgentId) ->
    Agent = genotype:dirty_read({agent, AgentId}),
    Substrate = genotype:dirty_read({substrate, Agent#agent.substrate_id}),
    {Substrate#substrate.densities, Substrate#substrate.linkform}.
```

**Why**: Python requires all agents in a batch to have the same template for efficient parallel execution.

### 3. Transparent to Exoself

Exoself doesn't know about batching:
- Calls `gpu_agents:evaluate_agent(AgentId)` normally
- Blocks waiting for result (gen_server:call)
- Receives `{ok, Fitness, ...}` or `{error, Reason}`
- Handles retries itself

### 4. Failure Handling at Exoself Level

**Strategy**: Return errors to exoself, let it decide retry logic.

**Benefits**:
- Simpler state management (no retry tracking in gpu_process_manager)
- Flexible retry policies per agent
- Spec rebuilt with current weights on retry
- No spec storage needed

---

## Implementation Components

### 1. State Structure

```erlang
-record(state, {
    port,                          % Python process port
    pending_requests = #{},        % AgentId -> {From, RequestId, Timestamp}
    request_counter = 0,
    
    %% Batching Coordinator
    batch_queues = #{},            % Template -> [{From, AgentId, Timestamp}, ...]
    batch_timers = #{},            % Template -> TimerRef
    batch_size = 16,               % From config
    batch_timeout_ms = 50,         % From config
    batch_min_size = 2             % From config
}).
```

**Key Points**:
- `batch_queues`: Separate queue per template, stores `{From, AgentId, Timestamp}`
- `pending_requests`: Tracks in-flight requests by AgentId (after batch sent)
  - Key: `AgentId`
  - Value: `{From, RequestId, Timestamp}`
  - Note: Since exoself blocks on `gen_server:call`, only one request per agent at a time
- No spec storage: Only `AgentId` needed - specs rebuilt on flush

### 2. Request Flow

#### Step 1: Exoself Requests Evaluation

```erlang
%% exoself.erl
case gpu_agents:evaluate_agent(S#state.agent_id) of
    {ok, Fitness, Cycles, Time, Goal} ->
        handle_eval_completed(S, Fitness, Cycles, Time, Goal);
    {error, Reason} ->
        handle_error(S, Reason)
end.

%% gpu_agents.erl
evaluate_agent(AgentId) ->
    case harvest_and_save_weights(AgentId) of
        {ok, _} ->
            gpu_process_manager:evaluate_agent(AgentId);
        {error, Reason} ->
            {error, {harvest_failed, Reason}}
    end.
```

#### Step 2: gpu_process_manager Queues Request

```erlang
handle_call({evaluate_agent, AgentId}, From, State) ->
    %% 1. Get agent template
    Template = get_agent_template(AgentId),
    
    %% 2. Add to appropriate batch queue
    Queue = maps:get(Template, State#state.batch_queues, []),
    NewEntry = {From, AgentId, erlang:timestamp()},
    NewQueue = [NewEntry | Queue],
    NewQueues = maps:put(Template, NewQueue, State#state.batch_queues),
    
    %% 3. Start timer if first request for this template
    NewTimers = case maps:get(Template, State#state.batch_timers, undefined) of
        undefined ->
            TimerRef = erlang:send_after(State#state.batch_timeout_ms, self(), 
                                         {flush_batch, Template}),
            maps:put(Template, TimerRef, State#state.batch_timers);
        _ExistingTimer ->
            State#state.batch_timers  % Timer already running
    end,
    
    %% 4. Check if should flush immediately
    case should_flush_batch(NewQueue, State) of
        true ->
            flush_batch(Template, NewQueues, NewTimers, State);
        false ->
            {noreply, State#state{
                batch_queues = NewQueues,
                batch_timers = NewTimers
            }}
    end.
```

#### Step 3: Batch Flush Logic

```erlang
should_flush_batch(Queue, State) ->
    QueueSize = length(Queue),
    (QueueSize >= State#state.batch_size) orelse
    (QueueSize >= State#state.batch_min_size andalso check_timeout(Queue, State)).

%% Helper: Check if oldest entry in queue has timed out
check_timeout(Queue, State) ->
    case Queue of
        [] -> false;
        [{_From, _AgentId, Timestamp} | _] ->
            %% Check if oldest entry has exceeded timeout
            Elapsed = timer:now_diff(erlang:timestamp(), Timestamp) div 1000,  % Convert to ms
            Elapsed >= State#state.batch_timeout_ms
    end.

flush_batch(Template, Queues, Timers, State) ->
    %% 1. Extract batch from queue
    Queue = maps:get(Template, Queues, []),
    BatchSize = min(length(Queue), State#state.batch_size),
    {Batch, RemainingQueue} = lists:split(BatchSize, lists:reverse(Queue)),
    
    %% 2. Cancel timer
    case maps:get(Template, Timers, undefined) of
        undefined -> ok;
        TimerRef -> erlang:cancel_timer(TimerRef)
    end,
    NewTimers = maps:remove(Template, Timers),
    
    %% 3. Build specs for batch (rebuild from AgentIds)
    AgentIds = [AgentId || {_From, AgentId, _Timestamp} <- Batch],
    Specs = [gpu_agents:build_spec(AgentId) || AgentId <- AgentIds],
    
    %% 4. Send batch to Python
    RequestId = State#state.request_counter + 1,
    Payload = #{batch_evaluate => Specs, request_id => RequestId},
    send_batch_request(State#state.port, Payload),
    
    %% 5. Move to pending_requests
    %% Note: Since each exoself blocks on gen_server:call, we can use AgentId as key
    %% Multiple agents in a batch share the same RequestId for tracking
    Timestamp = erlang:timestamp(),
    NewPending = lists:foldl(fun({From, AgentId, _}, Acc) ->
        %% Store mapping: AgentId -> {From, RequestId, Timestamp}
        maps:put(AgentId, {From, RequestId, Timestamp}, Acc)
    end, State#state.pending_requests, Batch),
    
    %% 6. Update state
    NewQueues = case RemainingQueue of
        [] -> maps:remove(Template, Queues);
        _ -> maps:put(Template, RemainingQueue, Queues)
    end,
    
    {noreply, State#state{
        batch_queues = NewQueues,
        batch_timers = NewTimers,
        pending_requests = NewPending,
        request_counter = RequestId
    }}.
```

**Note**: The `pending_requests` structure needs to support multiple agents per batch. The above uses `AgentId` as key, but you may need to track by `RequestId` and maintain a list of agents per request. See "Batch Response Handling" below for the correct approach.

#### Step 4: Handle Batch Response

```erlang
handle_info({Port, {data, Data}}, State) when Port =:= State#state.port ->
    case binary:split(Data, <<" ">>, [global, trim_all]) of
        [<<"BATCH">> | _] ->
            handle_batch_response(Data, State);
        [<<"ERROR">> | _] ->
            handle_python_error(Data, State);
        _ ->
            {noreply, State}
    end.

handle_batch_response(Data, State) ->
    case parse_batch_response(Data) of
        {ok, RequestId, Results} ->
            %% Results: [{AgentId, Fitness, Cycles, Time, Goal}, ...]
            %% Match each result to its waiting exoself
            NewPending = lists:foldl(fun({AgentId, Fitness, Cycles, Time, Goal}, Acc) ->
                case maps:get(AgentId, Acc, undefined) of
                    {From, RequestId, _Timestamp} ->
                        %% Match found - reply and remove
                        gen_server:reply(From, {ok, Fitness, Cycles, Time, Goal}),
                        maps:remove(AgentId, Acc);
                    {From, OtherRequestId, _Timestamp} ->
                        %% AgentId found but different RequestId - shouldn't happen
                        qlog:gpu_manager(io_lib:format("GPU_MANAGER_WARNING | RequestId mismatch | AgentId=~p | Expected=~p | Got=~p", 
                            [AgentId, RequestId, OtherRequestId])),
                        Acc;
                    undefined ->
                        %% Agent not found - log warning but continue
                        qlog:gpu_manager(io_lib:format("GPU_MANAGER_ERROR | Result for unknown agent | AgentId=~p | RequestId=~p", 
                            [AgentId, RequestId])),
                        Acc
                end
            end, State#state.pending_requests, Results),
            
            {noreply, State#state{pending_requests = NewPending}};
        {error, Reason} ->
            %% Parse failure - fail all agents with this RequestId
            fail_batch_by_request_id(RequestId, State, {error, batch_parse_failed})
    end.
```

---

## Failure Handling Strategy

### Failure Scenarios

1. **Python Process Crashes**
   - Detect: `{Port, {exit_status, Status}}`
   - Action: Fail all pending + queued requests, restart Python

2. **Python Returns Error**
   - Detect: `"ERROR <message>\n"` response
   - Action: Return error to exoself (let it retry)

3. **Batch Parse Failure**
   - Detect: Can't parse batch response
   - Action: Fail all agents in that batch

4. **Individual Agent Failure in Batch**
   - Detect: Agent missing from results
   - Action: Return `{error, missing_result}` to that agent

5. **Request Timeout**
   - Detect: gen_server:call timeout (120s)
   - Action: Exoself handles timeout, can retry

### Error Response Parsing

```erlang
handle_python_error(Data, State) ->
    %% Format: "ERROR <request_id> <error_message>" or "ERROR <error_message>"
    Tokens = binary:split(Data, <<" ">>, [global, trim_all]),
    case Tokens of
        [<<"ERROR">>, ReqIdBin | ErrorMsgParts] ->
            RequestId = try binary_to_integer(ReqIdBin) catch _:_ -> undefined end,
            ErrorMsg = binary_to_list(list_to_binary(lists:join(" ", ErrorMsgParts))),
            
            if
                RequestId =/= undefined ->
                    %% Error for specific batch - fail all agents with this RequestId
                    fail_batch_by_request_id(RequestId, State, {error, {gpu_evaluation_failed, ErrorMsg}});
                true ->
                    %% General error - fail all pending
                    fail_all_pending(State, {error, {python_error, ErrorMsg}})
            end;
        _ ->
            {noreply, State}
    end.
```

### Python Crash Handling

```erlang
handle_info({Port, {exit_status, Status}}, State) when Port =:= State#state.port ->
    qlog:gpu_manager(io_lib:format("GPU_MANAGER_PYTHON_EXIT | Status=~p", [Status])),
    
    %% Fail all pending in-flight requests
    maps:foreach(fun(_AgentId, {From, _RequestId, _Timestamp}) ->
        gen_server:reply(From, {error, python_process_crashed})
    end, State#state.pending_requests),
    
    %% Fail all queued requests
    maps:foreach(fun(_Template, Queue) ->
        lists:foreach(fun({From, _AgentId, _Timestamp}) ->
            gen_server:reply(From, {error, python_process_crashed})
        end, Queue)
    end, State#state.batch_queues),
    
    %% Restart Python process
    case exo_gpu_port:start() of
        {ok, NewPort} ->
            {noreply, State#state{
                port = NewPort,
                pending_requests = #{},
                batch_queues = #{},
                batch_timers = #{}
            }};
        {error, Reason} ->
            {stop, {port_exit, Status}, State}
    end.
```

---

## Exoself Modifications

### Minimal Changes Required

**Only the error handling section in `loop(S,gt)` needs modification** (lines 159-169). The rest of the file remains unchanged.

### Current Code (Lines 159-169)

```erlang
case gpu_agents:evaluate_agent(S#state.agent_id) of
    {ok, Fitness, Cycles, Time, GoalReachedFlag} ->
        handle_eval_completed(S, Fitness, Cycles, Time, GoalReachedFlag);
    {error, python_process_crashed} ->
        io:format("Agent ~p: GPU evaluation failed (Python crashed), assigning penalty fitness~n", [S#state.agent_id]),
        handle_eval_completed(S, -1000, 0, 0, false);
    {error, Reason} ->
        erlang:error({gpu_evaluation_failed, Reason})
end;
```

### Modified Code (Enhanced Error Handling)

```erlang
case gpu_agents:evaluate_agent(S#state.agent_id) of
    {ok, Fitness, Cycles, Time, GoalReachedFlag} ->
        handle_eval_completed(S, Fitness, Cycles, Time, GoalReachedFlag);
    
    {error, python_process_crashed} ->
        %% Python crashed - retry once after delay
        io:format("Agent ~p: Python crashed, retrying...~n", [S#state.agent_id]),
        timer:sleep(2000),
        case gpu_agents:evaluate_agent(S#state.agent_id) of
            {ok, Fitness, Cycles, Time, GoalReachedFlag} ->
                handle_eval_completed(S, Fitness, Cycles, Time, GoalReachedFlag);
            _ ->
                %% Still failed after retry - assign penalty
                io:format("Agent ~p: GPU evaluation failed after retry, assigning penalty fitness~n", [S#state.agent_id]),
                handle_eval_completed(S, -1000, 0, 0, false)
        end;
    
    {error, {gpu_evaluation_failed, ErrorMsg}} ->
        %% Check if error is retryable
        case is_retryable_error(ErrorMsg) of
            true ->
                %% Transient error - retry after delay
                io:format("Agent ~p: Transient error (~p), retrying...~n", [S#state.agent_id, ErrorMsg]),
                timer:sleep(1000),
                loop(S, gt);  % Retry by calling evaluate_agent again
            false ->
                %% Permanent failure - assign penalty
                io:format("Agent ~p: GPU evaluation failed (~p), assigning penalty fitness~n", [S#state.agent_id, ErrorMsg]),
                handle_eval_completed(S, -1000, 0, 0, false)
        end;
    
    {error, Reason} ->
        %% Other error - assign penalty
        io:format("Agent ~p: GPU evaluation failed (~p), assigning penalty fitness~n", [S#state.agent_id, Reason]),
        handle_eval_completed(S, -1000, 0, 0, false)
end.
```

### Helper Function (Add at end of file)

```erlang
%% Helper: Check if error is retryable (transient failure)
is_retryable_error(ErrorMsg) when is_list(ErrorMsg) ->
    ErrorLower = string:lowercase(ErrorMsg),
    RetryablePatterns = ["timeout", "connection", "pipe", "broken", "memory", "temporary", "busy", "resource"],
    lists:any(fun(Pattern) -> 
        string:str(ErrorLower, Pattern) > 0 
    end, RetryablePatterns);
is_retryable_error(_ErrorMsg) ->
    false.
```

### Summary of Exoself Changes

- **Lines Modified**: ~15 lines (out of 560 total)
- **Functions Added**: 1 helper function (`is_retryable_error/1`)
- **What Stays Same**: All other functions, state record, prep logic, linking functions, backup/terminate functions

**Key Point**: Exoself retries by calling `gpu_agents:evaluate_agent(AgentId)` again, which rebuilds the spec with current weights from the database.

---

## Step-by-Step Implementation

### Phase 1: Configuration

**File**: `erlang/config.erl`

```erlang
%% GPU Batching Configuration
gpu_batch_size() -> 16.              % Max agents per batch
gpu_batch_timeout() -> 50.           % Max wait time before flush (milliseconds)
gpu_batch_min_size() -> 2.           % Min agents before sending
```

**Notes**:
- The config function is `gpu_batch_timeout()` (returns milliseconds)
- The state field should be named `batch_timeout_ms` for clarity
- Initialize state in `init/1`:
  ```erlang
  batch_timeout_ms = config:gpu_batch_timeout()
  ```

### Phase 2: Template Detection

**File**: `erlang/gpu_process_manager.erl`

```erlang
%% @private Get agent template (densities + linkform)
get_agent_template(AgentId) ->
    Agent = genotype:dirty_read({agent, AgentId}),
    Substrate = genotype:dirty_read({substrate, Agent#agent.substrate_id}),
    {Substrate#substrate.densities, Substrate#substrate.linkform}.
```

**Note**: This function reads from the genotype database. It's called for each request, so ensure it's efficient (dirty_read is fast).

### Phase 3: Batch Queue Management

**File**: `erlang/gpu_process_manager.erl`

```erlang
%% Add request to batch queue
add_to_batch_queue(Template, From, AgentId, State) ->
    Queue = maps:get(Template, State#state.batch_queues, []),
    NewEntry = {From, AgentId, erlang:timestamp()},
    NewQueue = [NewEntry | Queue],
    NewQueues = maps:put(Template, NewQueue, State#state.batch_queues),
    
    %% Start timer if needed
    NewTimers = case maps:get(Template, State#state.batch_timers, undefined) of
        undefined ->
            TimerRef = erlang:send_after(State#state.batch_timeout_ms, self(), 
                                         {flush_batch, Template}),
            maps:put(Template, TimerRef, State#state.batch_timers);
        _ ->
            State#state.batch_timers
    end,
    
    {NewQueues, NewTimers}.
```

### Phase 4: Flush Logic

**File**: `erlang/gpu_process_manager.erl`

```erlang
should_flush_batch(Queue, State) ->
    QueueSize = length(Queue),
    (QueueSize >= State#state.batch_size) orelse
    (QueueSize >= State#state.batch_min_size andalso check_timeout(Queue, State)).

%% Helper: Check if oldest entry in queue has timed out
check_timeout(Queue, State) ->
    case Queue of
        [] -> false;
        [{_From, _AgentId, Timestamp} | _] ->
            %% Check if oldest entry has exceeded timeout
            Elapsed = timer:now_diff(erlang:timestamp(), Timestamp) div 1000,  % Convert to ms
            Elapsed >= State#state.batch_timeout_ms
    end.

handle_info({flush_batch, Template}, State) ->
    Queue = maps:get(Template, State#state.batch_queues, []),
    case Queue of
        [] ->
            {noreply, State};
        _ ->
            flush_batch(Template, State)
    end.
```

### Phase 5: Error Handling

**File**: `erlang/gpu_process_manager.erl`
- Add `handle_python_error/2`
- Add `fail_all_pending/2` - Fail all pending requests
- Add `fail_all_queued/2` - Fail all queued requests
- Add `fail_batch_by_request_id/3` - Fail all agents with specific RequestId
- Update `handle_info` for Python crashes

**Helper Functions**:

```erlang
%% Fail all pending requests
fail_all_pending(State, Error) ->
    maps:foreach(fun(_AgentId, {From, _RequestId, _Timestamp}) ->
        gen_server:reply(From, Error)
    end, State#state.pending_requests).

%% Fail all queued requests
fail_all_queued(State, Error) ->
    maps:foreach(fun(_Template, Queue) ->
        lists:foreach(fun({From, _AgentId, _Timestamp}) ->
            gen_server:reply(From, Error)
        end, Queue)
    end, State#state.batch_queues).

%% Fail all agents in a specific batch (by RequestId)
fail_batch_by_request_id(RequestId, State, Error) ->
    %% Find all agents with this RequestId
    AgentsToFail = maps:fold(fun(AgentId, {From, ReqId, _Timestamp}, Acc) ->
        if
            ReqId == RequestId ->
                gen_server:reply(From, Error),
                [AgentId | Acc];
            true ->
                Acc
        end
    end, [], State#state.pending_requests),
    
    %% Remove failed agents from pending
    NewPending = lists:foldl(fun(AgentId, Acc) ->
        maps:remove(AgentId, Acc)
    end, State#state.pending_requests, AgentsToFail),
    
    {noreply, State#state{pending_requests = NewPending}}.
```

**File**: `erlang/exoself.erl`
- Modify error handling in `loop(S, gt)` (lines 159-169)
  - Add retry for `python_process_crashed`
  - Add retry for transient `{gpu_evaluation_failed, ErrorMsg}` errors
  - Add `is_retryable_error/1` helper function
- **Total changes**: ~15 lines modified, 1 helper function added

### Phase 6: Testing

1. **Unit Tests**: Template detection, queue management
2. **Integration Tests**: Batch flush, error handling
3. **Performance Tests**: Measure speedup with batching
4. **Failure Tests**: Python crash, parse errors, timeouts

---

## Testing Strategy

### Test Cases

1. **Basic Batching**
   - 3 agents with same template → should batch together
   - Verify all receive results

2. **Template Separation**
   - 2 agents with template A, 2 with template B
   - Should create 2 separate batches

3. **Timeout Flush**
   - 1 agent waits 50ms → should flush even if batch_size not reached

4. **Size Flush**
   - 16 agents arrive quickly → should flush immediately

5. **Python Crash**
   - Python crashes mid-batch → all pending + queued should get errors

6. **Parse Error**
   - Malformed batch response → all agents in batch should get errors

7. **Retry Logic**
   - Transient error → exoself should retry
   - Permanent error → exoself should assign penalty fitness

### Performance Benchmarks

- **Before**: 20 agents × 100ms = 2000ms total
- **After (batched)**: Batch of 16 agents = ~150ms, Batch of 4 = ~50ms = 200ms total
- **Expected**: 10× speedup

---

## Configuration

### Required Config Parameters

```erlang
%% config.erl
gpu_batch_size() -> 16.              % Max agents per batch
gpu_batch_timeout() -> 50.           % Max wait time before flush (ms)
gpu_batch_min_size() -> 2.           % Min agents before sending
```

### Tuning Guidelines

- **batch_size**: Start with 16, increase if GPU memory allows (32, 64)
  - Larger batches = better GPU utilization but higher memory usage
  - MPS GPU typically handles 16-32 agents efficiently
- **batch_timeout**: Balance latency vs throughput (50-100ms)
  - Lower timeout = faster response for single agents but less batching
  - Higher timeout = better batching but higher latency for first agent
- **batch_min_size**: Minimum 2 to ensure batching benefits
  - Prevents sending single agents (no batching benefit)
  - Can be set to 1 if you want immediate single-agent evaluation

---

## Summary

### Key Design Decisions

1. ✅ **No Spec Storage**: Rebuild from AgentId (simpler, correct weights)
2. ✅ **Template-Based Grouping**: Separate queues per template
3. ✅ **Transparent Batching**: Exoself unaware of batching
4. ✅ **Exoself-Level Retries**: Flexible, no state in gpu_process_manager
5. ✅ **Persistent Python Process**: Single process for all evaluations

### Expected Benefits

- **5-8× speedup** for batched agents
- **60% reduction** in total time (persistent + compression)
- **99% memory reduction** (single process)
- **Robust failure handling** (retries, error propagation)

### Implementation Checklist

- [ ] Add configuration parameters to `config.erl`
- [ ] Implement template detection in `gpu_process_manager.erl`
- [ ] Implement batch queue management
- [ ] Implement flush logic (size + timeout)
- [ ] Implement batch sending
- [ ] Implement batch response handling
- [ ] Implement error handling (Python errors, crashes)
- [ ] Implement exoself retry logic (minimal changes)
- [ ] Add logging and monitoring
- [ ] Test with 2-32 agents
- [ ] Performance benchmarking
- [ ] Documentation updates

### Exoself Modification Summary

- **Lines Changed**: ~15 lines (error handling only)
- **Functions Added**: 1 helper (`is_retryable_error/1`)
- **Risk Level**: Low (only error handling enhanced)
- **Backward Compatible**: Yes (same API, better error handling)

---

## Important Implementation Notes

### 1. Batch Response Matching

**Critical**: When handling batch responses, Python returns results as a list of `{AgentId, Fitness, ...}` tuples. The `pending_requests` map uses `AgentId` as the key for efficient lookup.

**Why this works**:
- Each exoself blocks on `gen_server:call`, so only one request per agent at a time
- Multiple agents in a batch share the same `RequestId` for tracking
- Results are matched by `AgentId`, not `RequestId`

### 2. Spec Rebuilding on Flush

When flushing a batch, specs are rebuilt from `AgentId`:

```erlang
AgentIds = [AgentId || {_From, AgentId, _Timestamp} <- Batch],
Specs = [gpu_agents:build_spec(AgentId) || AgentId <- AgentIds],
```

**This ensures**:
- Current weights are used (after memetic tuning)
- No stale spec data
- Memory efficient (no spec storage)

### 3. Timer Management

- **Start timer**: When first request arrives for a template
- **Cancel timer**: When batch is flushed (size or timeout)
- **Timer expiry**: Sends `{flush_batch, Template}` message to self

**Important**: Check if timer exists before starting a new one to avoid duplicate timers.

### 4. Error Handling Order

1. **Python crash**: Highest priority - affects all requests
2. **Batch parse error**: Affects all agents in that batch
3. **Individual agent error**: Only affects that specific agent
4. **Timeout**: Handled by gen_server:call timeout mechanism

### 5. Memory Considerations

- **Batch queues**: Store only `{From, AgentId, Timestamp}` - minimal memory
- **Pending requests**: Store `{From, RequestId, Timestamp}` - minimal memory
- **No spec storage**: Specs rebuilt on flush (temporary, then garbage collected)
- **Expected memory**: ~100 bytes per queued agent, ~50 bytes per pending agent

### 6. Concurrency Safety

- **gen_server**: All operations are serialized (safe)
- **Multiple templates**: Separate queues per template (no conflicts)
- **Result matching**: AgentId-based lookup (O(1) with maps)

---

**Next Steps**: Implement Phase 1 (Configuration) and Phase 2 (Template Detection), then proceed with batch queue management.
