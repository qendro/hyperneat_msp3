# Erlang-Python Port Communication Guide

This document explains how the Erlang-Python port communication system works in this HyperNEAT implementation. This architecture enables efficient GPU-based neural network evaluation by maintaining a persistent Python process that communicates with Erlang via stdin/stdout.

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Port Creation and Lifecycle](#port-creation-and-lifecycle)
3. [Communication Protocol](#communication-protocol)
4. [Data Encoding](#data-encoding)
5. [Request/Response Flow](#requestresponse-flow)
6. [Batching Mechanism](#batching-mechanism)
7. [Error Handling](#error-handling)
8. [Key Implementation Details](#key-implementation-details)

---

## Architecture Overview

The system uses Erlang's **port mechanism** to spawn and communicate with a persistent Python process. The Python process runs continuously, processing commands sent from Erlang and returning results.

```
┌─────────────────┐
│  Erlang VM      │
│                 │
│  ┌───────────┐  │
│  │ exoself   │  │
│  │ (agent)   │  │
│  └─────┬─────┘  │
│        │        │
│  ┌─────▼─────┐  │
│  │gpu_process│  │  Port (stdin/stdout)
│  │_manager   │◄─┼──────────────────────┐
│  └─────┬─────┘  │                      │
│        │        │                      │
│  ┌─────▼─────┐  │                      │
│  │exo_gpu_   │  │                      │
│  │port       │  │                      │
│  └───────────┘  │                      │
└─────────────────┘                      │
                                         │
                                         ▼
                              ┌──────────────────┐
                              │  Python Process  │
                              │                  │
                              │  gpu_runtime.py  │
                              │  (persistent)    │
                              └──────────────────┘
```

### Key Components

1. **`exo_gpu_port.erl`**: Low-level port interface
   - Spawns Python process
   - Handles binary protocol
   - Manages port lifecycle

2. **`gpu_process_manager.erl`**: Batch coordinator (gen_server)
   - Accumulates evaluation requests
   - Batches requests by template
   - Manages pending requests and responses

3. **`gpu_runtime.py`**: Persistent Python process
   - Main event loop reading from stdin
   - Executes agent evaluations on GPU
   - Returns results via stdout

---

## Port Creation and Lifecycle

### Starting the Python Process

The port is created in `exo_gpu_port.erl`:

```erlang
start() ->
    Python = get_python_executable(),
    case filelib:is_file(Python) of
        false ->
            {error, {python3_not_found, Python}};
        true ->
            start_with_python(Python)
    end.

start_with_python(Python) ->
    Script = script_path(),  % Finds python/gpu_runtime.py
    Port = open_port(
        {spawn_executable, Python},
        [{args, [Script]}, binary, exit_status]
    ),
    {ok, Port}.
```

**Key Points:**
- Uses `spawn_executable` to launch Python with the script
- `binary` mode: all I/O is binary (not text)
- `exit_status`: Erlang receives exit status when Python process dies
- Python script path is resolved relative to the Erlang module location

### Port Lifecycle Management

The port is managed by `gpu_process_manager.erl` as a gen_server:

```erlang
init([]) ->
    process_flag(trap_exit, true),
    case exo_gpu_port:start() of
        {ok, Port} ->
            {ok, #state{port = Port, ...}};
        {error, Reason} ->
            {stop, Reason}
    end.
```

**Process Monitoring:**
- `trap_exit` flag ensures the gen_server receives `{'EXIT', Port, Reason}` messages
- On Python crash, the manager can restart the port or fail pending requests

### Stopping the Port

```erlang
stop(Port) when is_port(Port) ->
    catch erlang:port_close(Port),
    ok.
```

---

## Communication Protocol

### Binary Message Format

All messages follow this structure:

```
[Length: 4 bytes (big-endian uint32)]
[Command: 1 byte]
[Payload: variable length (compressed ETF)]
```

**Example:**
```
Length = 1000 (0x000003E8)
Command = 0x02 (batch_evaluate)
Payload = [compressed ETF bytes...]
```

### Command Codes

| Code | Command | Description |
|------|---------|-------------|
| `0x01` | `evaluate_agent` | Single agent evaluation (legacy) |
| `0x02` | `batch_evaluate` | Batch of agents (current) |
| `0x04` | `shutdown` | Graceful shutdown |

### Sending Messages (Erlang → Python)

```erlang
send_batch_request(Port, Payload, RequestId) ->
    Command = 16#02,  % batch_evaluate
    Bin = term_to_binary(Payload),
    Compressed = zlib:compress(Bin),
    Len = byte_size(Compressed) + 1,  % +1 for command byte
    Data = <<Len:32/big-unsigned-integer, Command:8, Compressed/binary>>,
    erlang:port_command(Port, Data).
```

**Steps:**
1. Convert Erlang term to binary (ETF encoding)
2. Compress with zlib
3. Prepend length (4 bytes) and command (1 byte)
4. Send via `port_command/2`

### Receiving Messages (Python → Erlang)

Python sends text responses (newline-terminated):

```python
def read_exact(count: int) -> bytes:
    """Read exactly count bytes from stdin."""
    data = b""
    while len(data) < count:
        chunk = sys.stdin.buffer.read(count - len(data))
        if not chunk:
            return b""
        data += chunk
    return data

def main():
    while True:
        # Read length prefix
        header = read_exact(4)
        length = struct.unpack(">I", header)[0]
        
        # Read command
        command_byte = read_exact(1)
        command_id = command_byte[0]
        
        # Read payload
        payload = read_exact(length - 1)
        
        # Process command
        if command_id == 0x02:
            response = handle_batch_evaluate(payload)
        
        # Send response (text, newline-terminated)
        sys.stdout.buffer.write(response.encode('utf-8') + b'\n')
        sys.stdout.buffer.flush()
```

**Response Format:**
- Text string (UTF-8)
- Newline-terminated (`\n`)
- Space-separated tokens

**Example Response:**
```
BATCH 123 {1234.567,agent} 2347 800 19530 false {1234.568,agent} 1892 800 18200 false
```

---

## Data Encoding

### ETF (Erlang Term Format)

Erlang uses **ETF** (Erlang Term Format) to serialize data structures. This is a binary format that can represent:
- Atoms
- Integers (arbitrary precision)
- Floats
- Tuples
- Lists
- Maps (dictionaries)
- Binaries

**Erlang Side:**
```erlang
Payload = #{
    batch_evaluate => [Spec1, Spec2, ...],
    request_id => 123
},
Bin = term_to_binary(Payload),  % Converts to ETF binary
```

**Python Side:**
```python
def decode_etf(binary: bytes) -> Any:
    """Decode ETF binary to Python object."""
    # Custom pure-Python ETF decoder
    # Handles all ETF tag types (atoms, tuples, lists, maps, etc.)
    decoder = ETFDecoder(binary)
    return decoder.decode()
```

### Compression

Large payloads are compressed with **zlib** to reduce IPC overhead:

```erlang
Bin = term_to_binary(Payload),
Compressed = zlib:compress(Bin),
% Compression ratio typically 2-3x for neural network weights
```

**Python decompression:**
```python
decompressed = zlib.decompress(payload)
decoded = decode_etf(decompressed)
```

### Data Structure Example

A typical agent spec payload:

```erlang
#{
    batch_evaluate => [
        #{
            agent => #{
                id => {1234.567, agent},
                generation => 42,
                ...
            },
            substrate => #{
                densities => [20, 5, 1],
                linkform => l2l_feedforward,
                ...
            },
            connections => #{
                weight_matrices => [
                    #{
                        from_layer => 0,
                        to_layer => 1,
                        from_dim => 20,
                        to_dim => 5,
                        weights => [0.1, 0.2, ...]  % Flat list, row-major
                    },
                    ...
                ],
                layer_sizes => [20, 5, 1]
            },
            ...
        },
        ...
    ],
    request_id => 123
}
```

---

## Request/Response Flow

### Single Agent Evaluation (Legacy)

**Erlang Side:**
```erlang
% In gpu_process_manager.erl
evaluate_agent(AgentId) ->
    gen_server:call(?MODULE, {evaluate_agent, AgentId}, infinity).

handle_call({evaluate_agent, AgentId}, From, State) ->
    % Add to batch queue (transparent batching)
    Queue = maps:get(Template, State#state.batch_queues, []),
    NewEntry = {From, AgentId, erlang:timestamp()},
    NewQueue = [NewEntry | Queue],
    % Flush if batch size reached or timeout
    case should_flush_batch(NewQueue, State) of
        true -> flush_batch(Template, State);
        false -> {noreply, State#state{batch_queues = ...}}
    end.
```

**Python Side:**
```python
def _handle_evaluate_agent(self, payload: bytes) -> str:
    # Decompress and decode
    decoded = decode_etf(zlib.decompress(payload))
    spec = build_agent_spec(decoded['gpu_spec'])
    
    # Execute
    agent = FusedAgent(spec, device=self.device)
    fitness = agent.execute_episode()
    
    # Format response
    fitness_scaled = int(fitness * 1000)  # Scale for integer transmission
    return f"EVAL {request_id} {fitness_scaled} {cycles} {time} {goal}"
```

### Batch Evaluation (Current)

**Erlang Side:**
```erlang
flush_batch(Template, State) ->
    % Rebuild specs from AgentIds
    Specs = [gpu_agents:build_spec(AgentId) || AgentId <- AgentIds],
    
    % Send batch request
    Payload = #{
        batch_evaluate => Specs,
        request_id => RequestId
    },
    send_batch_request(State#state.port, Payload, RequestId),
    
    % Store pending requests
    NewPending = lists:foldl(fun({From, AgentId, _}, Acc) ->
        maps:put(AgentId, {From, RequestId, Timestamp}, Acc)
    end, State#state.pending_requests, Batch),
    {noreply, State#state{pending_requests = NewPending}}.
```

**Python Side:**
```python
def _handle_batch_evaluate(self, payload: bytes) -> str:
    # Decode
    decoded = decode_etf(zlib.decompress(payload))
    specs = [build_agent_spec(s) for s in decoded['batch_evaluate']]
    
    # Execute batch (parallel on GPU)
    results = self.batch_manager.execute_batch(specs, self.device)
    
    # Format response
    response_parts = ["BATCH", str(request_id)]
    for result in results:
        response_parts.extend([
            str(result['agent_id']),
            str(int(result['fitness'] * 1000)),
            str(result['cycles']),
            str(result['time']),
            str(result['goal']).lower()
        ])
    return " ".join(response_parts)
```

**Erlang Response Handling:**
```erlang
handle_info({Port, {data, Data}}, State) ->
    case binary:split(Data, <<" ">>, [global, trim_all]) of
        [<<"BATCH">> | _] ->
            handle_batch_response(Data, State);
        ...
    end.

handle_batch_response(Data, State) ->
    {ok, RequestId, Results} = parse_batch_response(Data),
    lists:foldl(fun({AgentId, Fitness, Cycles, Time, Goal}, PendingAcc) ->
        case maps:get(AgentId, PendingAcc) of
            {From, RequestId, _Timestamp} ->
                gen_server:reply(From, {ok, Fitness, Cycles, Time, Goal}),
                maps:remove(AgentId, PendingAcc);
            ...
        end
    end, State#state.pending_requests, Results).
```

---

## Batching Mechanism

### Transparent Batching

The system implements **transparent batching** on the Erlang side:

1. **Accumulation**: Multiple `evaluate_agent/1` calls are queued by template
2. **Flush Triggers**:
   - Batch size reached (e.g., 32 agents)
   - Timeout expired (e.g., 10ms)
   - Minimum size + oldest entry timeout
3. **Single Message**: All queued agents sent in one batch message
4. **Parallel Execution**: Python executes all agents in parallel on GPU
5. **Result Distribution**: Results matched to original requests and replied

### Batch Queue Structure

```erlang
-record(state, {
    port,
    batch_queues = #{},        % Template -> [{From, AgentId, Timestamp}]
    batch_timers = #{},        % Template -> TimerRef
    pending_requests = #{},    % AgentId -> {From, RequestId, Timestamp}
    batch_size = 32,
    batch_timeout_ms = 10,
    batch_min_size = 1
}).
```

**Template Key:**
- `{Densities, LinkForm}` - Groups agents with same substrate structure
- Enables efficient GPU batching (same layer sizes)

### Flush Logic

```erlang
should_flush_batch(Queue, State) ->
    QueueSize = length(Queue),
    (QueueSize >= State#state.batch_size) orelse
    (QueueSize >= State#state.batch_min_size andalso check_timeout(Queue, State)).

flush_batch(Template, State) ->
    % Cancel timer
    % Take up to batch_size agents
    % Rebuild specs from AgentIds (fresh from database)
    % Send batch request
    % Move to pending_requests
    % Update queues
```

### Python Batch Execution

```python
class BatchedFusedAgent:
    def __init__(self, agent_specs: List[Any], device: str):
        # All agents must share same template
        # Build shared substrate structure
        # Stack weight matrices: [batch_size, to_dim, from_dim]
        # Build sensors/actuators
    
    def execute_batch(self) -> List[Dict]:
        # Batched forward pass through substrate
        # obs_buffer: [batch_size, timesteps, obs_dim]
        # actions: [batch_size, timesteps, action_dim]
        # Compute fitness for each agent
        return results
```

**Key Optimization:**
- Weight matrices stacked: `[batch_size, to_dim, from_dim]`
- Single forward pass processes all agents in parallel
- Observations shared (same scape data for all agents)

---

## Error Handling

### Python Process Crashes

**Detection:**
```erlang
handle_info({'EXIT', Port, Reason}, State) ->
    % Fail all pending requests
    maps:foreach(fun(_AgentId, {From, _RequestId, _Timestamp}) ->
        gen_server:reply(From, {error, python_process_crashed})
    end, State#state.pending_requests),
    
    % Restart Python process
    case exo_gpu_port:start() of
        {ok, NewPort} ->
            {noreply, State#state{port = NewPort, pending_requests = #{}}};
        {error, StartReason} ->
            {stop, {restart_failed, StartReason}, State}
    end.
```

### Python Error Responses

**Python Side:**
```python
try:
    # ... execution ...
except Exception as e:
    return f"ERROR {str(e).replace(' ', '_')}"
```

**Erlang Side:**
```erlang
handle_info({Port, {data, Data}}, State) ->
    case binary:split(Data, <<" ">>, [global, trim_all]) of
        [<<"ERROR">> | _] ->
            handle_python_error(Data, State);
        ...
    end.

handle_python_error(Data, State) ->
    % Parse error message
    % Fail all agents in batch (if RequestId provided)
    % Or fail all pending (if general error)
```

### Timeout Handling

**Erlang:**
- `gen_server:call/3` with `infinity` timeout (waits for batch flush)
- Batch timeout ensures requests don't wait indefinitely

**Python:**
- No explicit timeout (relies on Erlang-side timeouts)
- Long-running operations should be avoided

### Spec Build Failures

```erlang
try
    Specs = [gpu_agents:build_spec(AgentId) || AgentId <- AgentIds],
    % ... send batch ...
catch
    _:BuildError ->
        % Return error to all waiting agents
        lists:foreach(fun({From, _AgentId, _Timestamp}) ->
            gen_server:reply(From, {error, {spec_build_failed, BuildError}})
        end, Batch)
end.
```

---

## Key Implementation Details

### 1. Port Binary Mode

**Why binary mode?**
- Efficient transmission of large payloads (neural network weights)
- No encoding/decoding overhead
- Direct byte-level control

**Erlang:**
```erlang
Port = open_port(..., [binary, exit_status])
```

**Python:**
```python
sys.stdin.buffer.read(count)  # Binary read
sys.stdout.buffer.write(data)  # Binary write
```

### 2. Agent ID Format

Agent IDs are Erlang tuples (e.g., `{1234.567, agent}`). When sent to Python:

**Erlang:**
```erlang
% AgentId is a tuple, encoded in ETF
% Python receives it as a tuple
```

**Python Response:**
```python
agent_id = result['agent_id']  # Tuple: (1234.567, 'agent')
# Format as Erlang term string
agent_id_str = "{" + ",".join(str(x) for x in agent_id) + "}"
# Replace spaces with underscores for token parsing
agent_id_str = agent_id_str.replace(' ', '_')
```

**Erlang Parsing:**
```erlang
parse_agent_id(IdBin) ->
    IdStr = binary_to_list(IdBin),
    IdStrFixed = re:replace(IdStr, "_", " ", [global, {return, list}]),
    case erl_scan:string(IdStrFixed ++ ".") of
        {ok, Tokens, _} ->
            case erl_parse:parse_term(Tokens) of
                {ok, Term} -> Term;
                ...
            end
    end.
```

### 3. Fitness Scaling

Fitness values are scaled by 1000 for integer transmission (avoids float precision issues):

**Python:**
```python
fitness_scaled = int(fitness * 1000)
response = f"EVAL ... {fitness_scaled} ..."
```

**Erlang:**
```erlang
FitnessScaled = binary_to_integer(FitBin),
Fitness = FitnessScaled / 1000.0
```

### 4. Weight Matrix Format

Weights are sent as flat lists in **row-major order**:

**Erlang:**
```erlang
% FromCoord outer loop, ToCoord inner loop
Weights = [Weight || FromCoord <- FromCoords, ToCoord <- ToCoords]
% Order: (from0,to0), (from0,to1), ..., (from1,to0), ...
```

**Python:**
```python
# Reshape as [from_dim, to_dim] then transpose to [to_dim, from_dim]
w = torch.tensor(weights).reshape(from_dim, to_dim).T
```

### 5. Template-Based Batching

Agents are grouped by substrate template:

```erlang
get_agent_template(AgentId) ->
    Agent = genotype:dirty_read({agent, AgentId}),
    Substrate = genotype:dirty_read({substrate, Agent#agent.substrate_id}),
    {Substrate#substrate.densities, Substrate#substrate.linkform}.
```

**Why?**
- Same template = same layer sizes
- Enables efficient GPU batching (stacked weight matrices)
- Reduces Python-side validation overhead

### 6. Persistent Process Benefits

**Old Approach (per-agent spawn):**
- Process spawn: ~1s overhead
- Spec decode: ~38s per agent
- Total: ~58s per agent

**New Approach (persistent):**
- No spawn overhead
- Spec decode: ~3s per agent (cached structures)
- Batch execution: ~20s for 32 agents (parallel)
- Total: ~23s per agent (or ~9.7s per agent in batch)

**Performance Gain:**
- ~60% faster per-agent time
- ~95% reduction in IPC overhead (1 message vs 32)

---

## Summary

This Erlang-Python port communication system provides:

1. **Efficient IPC**: Binary protocol with compression
2. **Persistent Process**: No spawn overhead
3. **Transparent Batching**: Automatic request aggregation
4. **Parallel Execution**: GPU-accelerated batch processing
5. **Robust Error Handling**: Crash recovery and error propagation
6. **Template-Based Grouping**: Optimal GPU utilization

The architecture balances simplicity (stdin/stdout) with performance (batching, compression) to achieve high-throughput neural network evaluation.

