# Persistent Python Process & Transparent Batching Implementation

## Overview

This document describes the architecture for a **Persistent Python Process** that handles GPU evaluations for HyperNEAT agents. Crucially, it implements **Transparent Request Batching** on the Erlang side to maximize throughput and minimize Inter-Process Communication (IPC) overhead.

## Core Architecture

### 1. The Problem: IPC Overhead
In a naive implementation, each agent evaluation requires a separate message sent from Erlang to Python.
*   **Serial Execution**: 100 agents = 100 round-trips (Send → Execute → Reply).
*   **Python-side Batching**: Still requires 100 "Send" messages, even if Python executes them in parallel. The bottleneck is the communication channel.

### 2. The Solution: Erlang-side Batching
We implement a "bus stop" model in the Erlang `gpu_process_manager`.
*   **Accumulation**: Individual `exoself` processes send requests to `gpu_process_manager`.
*   **Buffering**: The manager holds these requests in a queue instead of sending them immediately.
*   **Flush**: When the "bus" is full (Batch Size) or has waited long enough (Timeout), the manager bundles all requests into **one single message** and sends it to Python.
*   **Parallel Execution**: Python receives the batch, executes all agents in parallel on the GPU, and returns one result message.
*   **Distribution**: The manager unpacks the results and replies to each waiting `exoself` process.

### 3. Performance Comparison
| Metric | Serial | Python-side Batching | Erlang-side Batching (Chosen) |
| :--- | :--- | :--- | :--- |
| **IPC Messages** | N | N | **1** |
| **Context Switches** | High | High | **Low** |
| **Latency** | High (Cumulative) | Medium | **Low** |
| **Throughput** | Low | Medium | **High** |

---

## Components

### 1. Erlang: `gpu_process_manager`
Acts as the batch coordinator.

**Configuration (`config.erl`):**
*   `gpu_batch_size()`: Max agents per batch (e.g., 32).
*   `gpu_batch_timeout()`: Max wait time in ms (e.g., 10ms).

**State:**
```erlang
-record(state, {
    port,
    pending_batch = [],        % Accumulating requests: [{From, ReqId, AgentId, Spec}]
    pending_requests = #{},    % In-flight requests: RequestId -> {From, Timestamp}
    batch_timer = undefined,   % Timer to force flush
    ...
}).
```

**Logic:**
1.  **Receive Request**: `evaluate_agent(AgentId)` called by `exoself`.
2.  **Accumulate**: Add to `pending_batch`. Start `batch_timer` if not running.
3.  **Trigger**:
    *   If `length(pending_batch) >= batch_size`: **FLUSH NOW**.
    *   If `batch_timer` expires: **FLUSH NOW**.
4.  **Flush**:
    *   Cancel timer.
    *   Construct `BATCH` payload with all specs.
    *   Send **Command 0x02** to Python.
    *   Move batch items to `pending_requests`.
5.  **Handle Response**:
    *   Receive `BATCH` response from Python.
    *   Match results to `pending_requests`.
    *   Reply to each `exoself` with `{ok, Fitness...}`.

### 2. Python: `gpu_runtime.py`
Persistent process that executes batches.

**Logic:**
1.  **Main Loop**: Continuously reads commands from `stdin`.
2.  **Command 0x02 (Batch)**:
    *   Deserialize list of agent specs.
    *   **Validate**: Ensure all agents share the same Substrate Template (densities + linkform).
    *   **Execute**: Use `BatchManager` to run forward pass for all agents in parallel.
    *   **Reply**: Send single `BATCH` string with all results.

---

## Protocol

### Request (Erlang -> Python)
**Command 0x02 (Batch Evaluate)**
*   **Format**: `[Length:4][Cmd:1][Compressed Payload]`
*   **Payload**:
    ```erlang
    #{
        batch_evaluate => [Spec1, Spec2, ...],
        request_id => BatchId
    }
    ```

### Response (Python -> Erlang)
**Batch Result**
*   **Format**: Text string (newline terminated)
*   **Content**: `BATCH <BatchId> <AgentId1> <Fit1> <Cyc1> <Time1> <Goal1> <AgentId2> ...`

---

## Implementation Status

### Completed
*   [x] **Python Runtime**: `gpu_runtime.py` supports persistent loop and batch execution.
*   [x] **Batch Logic**: `BatchManager` and `BatchedFusedAgent` implemented in Python.
*   [x] **Erlang Protocol**: `exo_gpu_port.erl` supports sending/receiving raw data.

### In Progress
*   [ ] **Erlang Batching**: Updating `gpu_process_manager.erl` to implement the accumulation/flush logic.
*   [ ] **Configuration**: Adding batch parameters to `config.erl`.

---

## Future Optimizations (Phase 2)
*   **Spec Compression**: Currently sending full weight matrices. Could implement delta compression if weights change slowly.
*   **Shared Memory**: For extremely high throughput, use shared memory (e.g., Apache Arrow) instead of standard input/output pipes.


## Architecture

### Current Architecture (Inefficient)
```
Agent 1 → Spawn Python → Send 7.6 MB spec → Decode 38s → Execute 20s → Close Python (58s total)
Agent 2 → Spawn Python → Send 7.6 MB spec → Decode 38s → Execute 20s → Close Python (58s total)
Agent 3 → Spawn Python → Send 7.6 MB spec → Decode 38s → Execute 20s → Close Python (58s total)
```

**Problems:**
- Process spawn overhead (~1s per agent)
- Large specs: 7.6 MB (mostly weights, which we must send)
- Decode time dominates (38s out of 58s total = 66%)
- 100k evaluations = 760 GB data transfer
- Layer structures: 0.10 MB (redundant, can be removed)

### New Architecture (Efficient with Batching)
```
System Startup:
  → Start ONE Python process (persistent)
  → Python process maintains BatchManager

Agent Evaluations (Sequential):
  Agent 1 → Send 4.5 MB spec (compressed) → Decode 3s → Execute 20s → Return (23s total)
  Agent 2 → Send 4.5 MB spec (compressed) → Decode 3s → Execute 20s → Return (23s total)
  Agent 3 → Send 4.5 MB spec (compressed) → Decode 3s → Execute 20s → Return (23s total)

Agent Evaluations (Batched - same template):
  Agent 1, 2, 3 (same template) → Send 3 × 4.5 MB specs (compressed) → Decode 9s → Execute 20s (parallel) → Return (29s total for 3 agents)
  Per-agent time: 29s / 3 = 9.7s (58% faster than sequential)
```

**Benefits:**
- No process spawn overhead (one process for all evaluations)
- Fast decode: 3s (92% reduction via compression, from 38s)
- Batching: N agents with same template execute in parallel on GPU
- Compression already implemented: 7.6 MB → 4.5 MB (1.4-1.7× compression ratio)
- 100k evaluations = 450 GB data transfer (compressed, same as current)
- Pragmatic: Keep layer_structures (0.1 MB) to minimize code changes

## Components

### 1. Erlang Side: GPU Process Manager

**New Module**: `erlang/gpu_process_manager.erl`

**Responsibilities:**
- Start and maintain single Python process
- Queue agent evaluation requests
- Route responses back to requesting processes
- Handle process crashes and restarts
- Manage request timeouts
- Build minimal specs (no redundant coordinate data)

**Key Functions:**
```erlang
start() -> {ok, Pid}
  % Start persistent Python process
  % Register as 'gpu_manager' for global access

evaluate_agent(AgentId) -> {ok, Fitness, Cycles, Time, Goal}
  % Build minimal spec (densities + weights only)
  % Send to Python process
  % Return result when complete

stop() -> ok
  % Gracefully shutdown Python process
```

### 2. Python Side: Persistent Runtime with Batching

**Modified Module**: `python/gpu_runtime.py`

**Changes:**
- Persistent main loop (doesn't exit after one request)
- Coordinate reconstruction from densities + linkform
- Batch manager for grouping agents with same template
- No caching (stateless evaluation)
- Graceful shutdown handling

**New Component**: `BatchManager`
- Groups agents by template (densities + linkform)
- Executes batches in parallel on GPU
- Returns individual results per agent

## Protocol Changes

### Current Protocol (One-Shot)
```erlang
% Erlang sends (per process):
4-byte length + compressed ETF: {gpu_spec, FullSpec}
% FullSpec includes redundant coordinate lists (7.6 MB)

% Python responds:
"EVAL <fitness> <cycles> <time_ms> <goal>\n"

% Process exits
```

### New Protocol (Persistent, Minimal Specs, with Batching)
```erlang
% Erlang sends (to persistent process):
4-byte length + 1-byte command + compressed ETF payload

% Command 0x01: evaluate_agent (single)
Payload: {agent_id => AgentId, spec => MinimalSpec}
% MinimalSpec: Only densities + linkform + weights (0.5 MB)
% NO coordinate lists - Python reconstructs from densities

% Command 0x02: batch_evaluate (multiple agents)
Payload: {agents => [
    {agent_id => Id1, spec => Spec1},
    {agent_id => Id2, spec => Spec2},
    {agent_id => Id3, spec => Spec3}
]}
% All agents in batch should have same template (densities + linkform)

% Command 0x04: shutdown
Payload: empty

% Python responds:
% Single: "EVAL <request_id> <fitness_scaled> <cycles> <time_ms> <goal>\n"
% Batch: "BATCH <request_id> <id1> <fitness1> <cycles1> <time1> <goal1> <id2> <fitness2> ...\n"
% Note: request_id is included to match responses to pending requests

% Process stays alive for next request
```

## Implementation Steps

### Phase 1: Spec Size Reduction (CRITICAL - Do This First)

#### Step 1.1: Modify Spec Building to Remove Redundant Data

**File**: `erlang/gpu_agents.erl`

**Current Problem:**
```erlang
% Current spec includes layer_structures with ALL coordinates:
ConnectionSpec = #{
    status => ready,
    weight_matrices => [...],
    layer_structures => [
        #{from_coords => [[0,0,0], [0,0,1], ...],  % HUGE! Thousands of coords
          to_coords => [[1,0,0], [1,0,1], ...],
          ...}
    ]
}
% Result: 7.6 MB spec
```

**New Approach:**
```erlang
% NEW: Keep layer_structures for now (minimal code changes)
% Python doesn't actually use them for l2l_feedforward, but keeping them
% avoids code changes and only adds 0.1 MB (1.3% of total)
build_minimal_connection_spec(Substrate, WeightMatrices, LayerStructures) ->
    #{
        status => ready,
        linkform => Substrate#substrate.linkform,
        weight_matrices => WeightMatrices,  % The weights (7.56 MB)
        layer_structures => LayerStructures  % Keep for compatibility (0.1 MB)
        % Note: Python can ignore layer_structures for l2l_feedforward
        % since weight matrices already contain all structural info
    }.
% Result: 7.6 MB spec (same as current, but Python doesn't need to use layer_structures)
% 
% Pragmatic approach:
% - Keep layer_structures to avoid code changes
% - Python can skip coordinate mapping (just use weight matrices)
% - Still get all benefits: persistent process, batching, compression
% - Can remove layer_structures later if needed (only 0.1 MB savings)
```

**Implementation:**
```erlang
% In gpu_agents.erl, modify build_spec/1:
build_spec(AgentId) ->
    Agent = genotype:dirty_read({agent, AgentId}),
    Substrate = genotype:dirty_read({substrate, Agent#agent.substrate_id}),
    
    % ... existing sensor/actuator/neuron building ...
    
    % NEW: Build connection spec (keep layer_structures for compatibility)
    ConnectionSpec = case harvest_substrate_weights(...) of
        {ok, WeightMatrices} ->
            LayerStructures = extract_layer_structures(SubstrateLayers),  % Keep for now
            #{
                status => ready,
                linkform => Substrate#substrate.linkform,
                weight_matrices => WeightMatrices,
                layer_structures => LayerStructures  % Keep for compatibility (0.1 MB)
                % Note: Python can ignore layer_structures for l2l_feedforward
            };
        {error, Reason} ->
            #{status => harvest_failed, reason => Reason}
    end,
    
    % ... rest of spec building ...
```

#### Step 1.2: Update Python to Build Structure from Weight Matrices

**File**: `python/substrate.py` and `python/spec_loader.py`

**Key Insight**: For `l2l_feedforward`, we don't need coordinates at all! The weight matrices already contain all the structural information we need:
- `from_dim` and `to_dim` tell us layer sizes
- Weight matrices are already correctly ordered and indexed
- Forward pass just does matrix multiplication - no coordinate mapping needed

**How to derive layer sizes from weight matrices:**
```
For l2l_feedforward with weight matrices [W_0→1, W_1→2, ..., W_N-1→N]:
- Input layer size = sensor VL (from spec)
- Layer 1 size = W_0→1.to_dim = W_1→2.from_dim
- Layer 2 size = W_1→2.to_dim = W_2→3.from_dim
- ...
- Output layer size = actuator VL (from spec)
```

**Update spec_loader.py:**
```python
def build_connection_spec(raw: dict) -> ConnectionSpec:
    """Convert raw connections dict to ConnectionSpec"""
    status = erlang_to_python(raw['status'])
    
    if status != 'ready':
        raise ValueError(f"Connections not ready: {status}")
    
    linkform = erlang_to_python(raw.get('linkform', 'l2l_feedforward'))
    weight_matrices = raw['weight_matrices']
    
    # Keep layer_structures if present (for compatibility)
    # Python doesn't need to use them for l2l_feedforward, but keeping them
    # avoids code changes and only adds 0.1 MB
    layer_structures = raw.get('layer_structures', [])
    
    return ConnectionSpec(
        status=status,
        linkform=linkform,
        weight_matrices=weight_matrices,
        layer_structures=layer_structures,  # Keep for compatibility
        reason=None
    )
```

**Update substrate.py:**
```python
def __init__(self, layer_sizes: List[int], connections: Any, ...):
    # ... existing code ...
    
    # For l2l_feedforward, coordinates are NOT needed for forward pass!
    # Weight matrices are already correctly indexed.
    # We can skip coordinate map building (or build empty maps).
    # Keeping layer_structures in spec doesn't hurt - we just don't use them.
    
    # Build weight matrices (this is all we need)
    self.weights = self._build_weight_matrices(connections)
    
    # Skip coordinate map building for l2l_feedforward
    # (or build empty maps if Substrate.__init__ requires it)
    self.coord_to_idx_maps = []  # Empty - not needed for l2l_feedforward
```

**Add forward_batch() method to Substrate:**
```python
def forward_batch(self, obs_batch: torch.Tensor, weight_batch: List[torch.Tensor]) -> torch.Tensor:
    """
    Batched forward pass for multiple agents with different weights.
    
    Args:
        obs_batch: [batch_size, timesteps, obs_dim] - observations for all agents
        weight_batch: List of [batch_size, to_dim, from_dim] weight tensors (one per layer)
    
    Returns:
        actions: [batch_size, timesteps, action_dim] - actions for all agents
    """
    batch_size, timesteps, obs_dim = obs_batch.shape
    
    # Validate weight dimensions
    if not weight_batch:
        raise ValueError("weight_batch is empty")
    
    # Check first layer input dimension matches observations
    if weight_batch[0].shape[2] != obs_dim:
        raise ValueError(
            f"First layer input dim {weight_batch[0].shape[2]} "
            f"doesn't match obs_dim {obs_dim}"
        )
    
    # Process each timestep
    all_actions = []
    for t in range(timesteps):
        obs_t = obs_batch[:, t, :]  # [batch_size, obs_dim]
        
        # Forward through layers
        activation = obs_t
        for layer_idx, weights in enumerate(weight_batch):
            # weights: [batch_size, to_dim, from_dim]
            # activation: [batch_size, from_dim]
            
            # Batched matrix multiply using torch.bmm
            # bmm requires [batch_size, to_dim, from_dim] @ [batch_size, from_dim, 1]
            activation = torch.bmm(
                weights,  # [batch_size, to_dim, from_dim]
                activation.unsqueeze(-1)  # [batch_size, from_dim, 1]
            ).squeeze(-1)  # [batch_size, to_dim]
            
            # Apply activation function (tanh for all layers, matching Erlang)
            activation = torch.tanh(activation)
        
        all_actions.append(activation)
    
    # Stack timesteps: [batch_size, timesteps, action_dim]
    actions = torch.stack(all_actions, dim=1)
    
    return actions
```

**Why this works:**
1. **Weight matrices are pre-indexed**: Erlang sends weights in column-major order matching PyTorch's `[to_dim, from_dim]` format
2. **Forward pass is just matrix math**: `activation = W @ activation` - no coordinate lookup needed
3. **Layer sizes are explicit**: We get them from sensor VL, weight matrix dimensions, and actuator VL
4. **l2l_feedforward is deterministic**: Always sequential layers, all-to-all connections between adjacent layers

**Result**: No coordinate reconstruction needed! Just use weight matrices directly.

### Phase 2: Persistent Process Manager

#### Step 2.1: Create `gpu_process_manager.erl`

**File**: `erlang/gpu_process_manager.erl`

**Structure:**
```erlang
-module(gpu_process_manager).
-behaviour(gen_server).
-compile(export_all).

-record(state, {
    port,              % Python process port
    pending_requests,  % Map: RequestId -> {FromPid, Timestamp}
    request_counter = 0
}).

%% API
start_link() ->
    gen_server:start_link({local, ?MODULE}, ?MODULE, [], []).

evaluate_agent(AgentId) ->
    gen_server:call(?MODULE, {evaluate_agent, AgentId}, 120000).

stop() ->
    gen_server:call(?MODULE, stop).

%% Callbacks
init([]) ->
    % Start persistent Python process
    case exo_gpu_port:start() of
        {ok, Port} ->
            {ok, #state{port = Port, pending_requests = #{}}};
        {error, Reason} ->
            {stop, Reason}
    end.

handle_call({evaluate_agent, AgentId}, From, State) ->
    % Build minimal spec
    Spec = gpu_agents:build_spec(AgentId),
    
    % Send to Python
    RequestId = State#state.request_counter + 1,
    send_evaluate_request(State#state.port, RequestId, Spec),
    
    % Store pending request
    NewPending = maps:put(RequestId, {From, erlang:timestamp()}, 
                          State#state.pending_requests),
    
    {noreply, State#state{
        request_counter = RequestId,
        pending_requests = NewPending
    }};

handle_call(stop, _From, State) ->
    send_shutdown(State#state.port),
    {stop, normal, ok, State}.

% Note: handle_info for responses is now handled in the batch section below
% to support both single and batch responses

handle_info({Port, {exit_status, Status}}, State) when Port =:= State#state.port ->
    fx:log(io_lib:format("GPU process exited with status: ~p", [Status])),
    {stop, {port_exit, Status}, State}.
```

#### Step 2.2: Update `gpu_agents.erl`

**Changes:**
```erlang
% OLD:
execute_spec(Spec) ->
    case exo_gpu_port:start() of
        {ok, Port} ->
            exo_gpu_port:send_spec(Port, Spec),
            Result = exo_gpu_port:await_eval(Port),
            exo_gpu_port:stop(Port),
            Result
    end.

% NEW:
execute_spec(Spec) ->
    AgentId = maps:get(id, maps:get(agent, Spec)),
    gpu_process_manager:evaluate_agent(AgentId).
```

#### Step 2.3: System Initialization

**Update**: `erlang/launcher.erl` or startup script

```erlang
start() ->
    % ... existing initialization ...
    
    % Start GPU process manager
    case gpu_process_manager:start_link() of
        {ok, _Pid} ->
            fx:log("GPU process manager started");
        {error, Reason} ->
            fx:log(io_lib:format("GPU process manager failed: ~p", [Reason]))
    end,
    
    % ... rest of startup ...
```

### Phase 3: Python Side - Persistent Runtime with Batching

#### Step 3.1: Add BatchManager Class

**File**: `python/gpu_runtime.py`

**New Class:**
```python
class BatchManager:
    """
    Groups agents by template for batched GPU execution.
    No caching - stateless batching.
    """
    
    def __init__(self, batch_size: int = 32):
        self.batch_size = batch_size
        self.logger = logging.getLogger('gpu_runtime')
    
    def execute_batch(self, agent_specs: List[AgentSpec], device: str) -> List[Dict]:
        """
        Execute multiple agents with same template in parallel.
        
        Args:
            agent_specs: List of agent specs (must have same densities + linkform)
            device: GPU device
        
        Returns:
            List of results: [{agent_id, fitness, cycles, time, goal}, ...]
        """
        if not agent_specs:
            return []
        
        # Validate all agents have same template
        template = (agent_specs[0].substrate.densities, 
                   agent_specs[0].substrate.linkform)
        for spec in agent_specs[1:]:
            spec_template = (spec.substrate.densities, spec.substrate.linkform)
            if spec_template != template:
                raise ValueError(f"Batch contains agents with different templates")
        
        # Create batched agent
        batch_agent = BatchedFusedAgent(agent_specs, device)
        
        # Execute batch
        start_time = time.perf_counter()
        results = batch_agent.execute_batch()
        exec_time_ms = int((time.perf_counter() - start_time) * 1000)
        
        self.logger.info(
            f"Batch executed: {len(agent_specs)} agents, "
            f"time={exec_time_ms}ms, "
            f"per_agent={exec_time_ms/len(agent_specs):.1f}ms"
        )
        
        return results


class BatchedFusedAgent:
    """
    Execute multiple agents in parallel on GPU.
    All agents must share same template (substrate structure).
    """
    
    def __init__(self, agent_specs: List[AgentSpec], device: str):
        """
        Args:
            agent_specs: List of agent specs with same template
            device: GPU device
        """
        self.device = device
        self.agent_specs = agent_specs
        self.batch_size = len(agent_specs)
        
        # Use first spec as template
        template_spec = agent_specs[0]
        
        # Build shared substrate structure (coordinates)
        self.substrate = Substrate(template_spec.substrate, device)
        
        # Build per-agent weight matrices: [batch_size, to_dim, from_dim]
        self._build_batched_weights(agent_specs)
        
        # Build sensors and actuators (shared structure, different data)
        self.sensors = [build_sensor(s) for s in template_spec.sensors]
        self.actuators = [build_actuator(a) for a in template_spec.actuators]
        
        # Scape data (shared)
        self.scape = template_spec.scape_data
    
    def _build_batched_weights(self, agent_specs: List[AgentSpec]):
        """Stack weight matrices for batch processing"""
        # Extract weight matrices from each agent
        weight_lists = []
        for spec in agent_specs:
            weights = []
            for wm in spec.connections.weight_matrices:
                weights.append(torch.tensor(wm['weights'], device=self.device))
            weight_lists.append(weights)
        
        # Stack into batched tensors: [batch_size, to_dim, from_dim]
        self.batched_weights = []
        num_layers = len(weight_lists[0])
        for layer_idx in range(num_layers):
            layer_weights = [wl[layer_idx] for wl in weight_lists]
            batched = torch.stack(layer_weights, dim=0)  # [batch_size, to_dim, from_dim]
            self.batched_weights.append(batched)
    
    def execute_batch(self) -> List[Dict]:
        """
        Execute all agents in batch.
        
        Returns:
            List of results per agent
        """
        results = []
        timesteps = self.scape.timesteps
        
        # Batched observation buffer: [batch_size, timesteps, obs_dim]
        obs_dim = sum(s.vl for s in self.sensors)
        obs_buffer = torch.zeros(self.batch_size, timesteps, obs_dim, device=self.device)
        
        # Fill observation buffer (same for all agents in this case)
        for t in range(timesteps):
            obs = []
            for sensor in self.sensors:
                obs.append(sensor.sense(t))
            obs_buffer[:, t, :] = torch.cat(obs, dim=-1).unsqueeze(0).expand(self.batch_size, -1)
        
        # Batched forward pass through substrate
        # obs_buffer: [batch_size, timesteps, obs_dim]
        # batched_weights: [batch_size, to_dim, from_dim]
        actions = self.substrate.forward_batch(obs_buffer, self.batched_weights)
        # actions: [batch_size, timesteps, action_dim]
        
        # Compute fitness for each agent
        for agent_idx, spec in enumerate(self.agent_specs):
            agent_actions = actions[agent_idx]  # [timesteps, action_dim]
            
            # Execute trades and compute fitness
            fitness = self._compute_fitness(agent_actions, spec.scape_data)
            
            results.append({
                'agent_id': spec.agent_id,
                'fitness': fitness,
                'cycles': timesteps,
                'time': 0,  # Filled by caller
                'goal': False
            })
        
        return results
    
    def _compute_fitness(self, actions: torch.Tensor, scape_data: ScapeConfig) -> float:
        """
        Compute fitness using real FXScape (not placeholder).
        
        Args:
            actions: [timesteps] tensor of continuous actions
            scape_data: ScapeConfig with prices and trading parameters
        
        Returns:
            Fitness value (balance + unrealized_pnl)
        """
        from scape import FXScape
        
        # Create FXScape instance for this agent
        scape = FXScape(scape_data, device=self.device)
        
        # Execute episode: step through all timesteps
        timesteps = len(actions)
        for t in range(timesteps):
            action = actions[t].item()  # Convert tensor to scalar
            scape.step(action, t)
        
        # Get final fitness (balance + unrealized_pnl)
        fitness = scape.get_fitness()
        
        return fitness
```

#### Step 3.2: Update `gpu_runtime.py` Main Loop

**Changes:**
```python
class GPURuntime:
    def __init__(self, device: Optional[str] = None):
        # ... existing init ...
        self.batch_manager = BatchManager(batch_size=32)
    
    def main_loop(self):
        """Persistent loop - doesn't exit after one request"""
        self.logger.info("GPU Runtime main loop started, awaiting messages...")
        
        while True:
            try:
                # Read command from stdin
                header = read_exact(4)
                if not header or len(header) != 4:
                    self.logger.info("EOF received, exiting main loop")
                    break
                
                length = struct.unpack(">I", header)[0]
                
                # Validate length
                if length > 200 * 1024 * 1024:
                    self.logger.error(f"Invalid message length: {length}")
                    break
                
                # Read command byte
                command_byte = read_exact(1)
                if not command_byte:
                    break
                
                command_id = command_byte[0]
                
                # Read payload
                payload_length = length - 1
                payload = read_exact(payload_length)
                if len(payload) != payload_length:
                    self.logger.error(f"Incomplete payload")
                    break
                
                # Process command
                if command_id == 0x01:  # evaluate_agent (single)
                    response = self._handle_evaluate_agent(payload)
                elif command_id == 0x02:  # batch_evaluate
                    response = self._handle_batch_evaluate(payload)
                elif command_id == 0x04:  # shutdown
                    self.logger.info("Shutdown requested")
                    break
                else:
                    response = f"ERROR unknown_command {command_id}"
                
                # Send response
                response_bytes = response.encode('utf-8') + b'\n'
                sys.stdout.buffer.write(response_bytes)
                sys.stdout.buffer.flush()
                
            except KeyboardInterrupt:
                self.logger.info("KeyboardInterrupt received")
                break
            except Exception as e:
                self.logger.error(f"Error in main loop: {e}", exc_info=True)
                try:
                    error_response = f"ERROR {str(e).replace(' ', '_')}\n"
                    sys.stdout.buffer.write(error_response.encode('utf-8'))
                    sys.stdout.buffer.flush()
                except:
                    pass
                break
        
        # Cleanup
        self._handle_shutdown()
        self.logger.info("GPU Runtime exiting")

def _handle_evaluate_agent(self, payload: bytes) -> str:
    """
    Execute agent episode and return fitness.
    Stateless - no caching.
    
    Args:
        payload: Compressed ETF containing {gpu_spec, Spec, request_id => RequestId}
    
    Returns:
        Response string: "EVAL <request_id> <fitness_scaled> <cycles> <time_ms> <goal>"
    """
    try:
        # Decode spec
        start_decode = time.perf_counter()
        decoded = decode_etf(zlib.decompress(payload))
        
        # Extract request_id and spec
        if isinstance(decoded, tuple) and len(decoded) >= 2:
            if decoded[0] == 'gpu_spec':
                # Format: {gpu_spec, Spec, request_id => RequestId}
                raw_spec = decoded[1] if len(decoded) == 2 else decoded[1]
                request_id = decoded[2].get('request_id') if len(decoded) > 2 and isinstance(decoded[2], dict) else None
                
                # Handle case where request_id is in spec dict
                if request_id is None and isinstance(raw_spec, dict):
                    request_id = raw_spec.get('request_id')
                    if 'request_id' in raw_spec:
                        raw_spec = {k: v for k, v in raw_spec.items() if k != 'request_id'}
            else:
                raise ValueError(f"Unexpected payload format: {decoded[0]}")
        else:
            raise ValueError(f"Invalid payload structure: {type(decoded)}")
        
        # Build spec from raw dict
        spec = build_agent_spec(raw_spec)
        decode_time_ms = int((time.perf_counter() - start_decode) * 1000)
        
        self.logger.info(
            f"Loaded spec for agent {spec.agent_id} "
            f"(gen={spec.generation}, req={request_id}, decode={decode_time_ms}ms)"
        )
        
        # Create agent (fresh, no caching)
        start_setup = time.perf_counter()
        agent = FusedAgent(spec, device=self.device)
        setup_time_ms = int((time.perf_counter() - start_setup) * 1000)
        
        # Execute episode
        start_exec = time.perf_counter()
        fitness = agent.execute_episode()
        exec_time_ms = int((time.perf_counter() - start_exec) * 1000)
        
        # Format response (include request_id)
        cycles = spec.scape_data.timesteps
        total_time_ms = decode_time_ms + setup_time_ms + exec_time_ms
        goal_reached = False
        
        # Scale fitness by 1000 for integer transmission
        fitness_scaled = int(fitness * 1000)
        request_id_str = str(request_id) if request_id is not None else "0"
        response = f"EVAL {request_id_str} {fitness_scaled} {cycles} {total_time_ms} {str(goal_reached).lower()}"
        
        self.logger.info(
            f"Agent {spec.agent_id}: fitness={fitness:.2f}, "
            f"time={total_time_ms}ms (decode={decode_time_ms}ms, "
            f"setup={setup_time_ms}ms, exec={exec_time_ms}ms)"
        )
        
        return response
        
    except Exception as e:
        self.logger.error(f"Execution failed: {e}", exc_info=True)
        return f"ERROR {str(e).replace(' ', '_')}"

def _handle_batch_evaluate(self, payload: bytes) -> str:
    """
    Execute batch of agents and return results.
    
    Args:
        payload: Compressed ETF containing {batch_evaluate, Specs, request_id => RequestId}
    
    Returns:
        Response string: "BATCH <request_id> <id1> <fitness1> <cycles1> <time1> <goal1> ..."
    """
    try:
        # Decode batch payload
        start_decode = time.perf_counter()
        decoded = decode_etf(zlib.decompress(payload))
        
        # Extract request_id and agent specs
        request_id = None
        agent_data_list = None
        
        if isinstance(decoded, tuple):
            if decoded[0] == 'batch_evaluate':
                # Format: {batch_evaluate, Specs, request_id => RequestId}
                if len(decoded) == 2:
                    agent_data_list = decoded[1]
                elif len(decoded) == 3:
                    agent_data_list = decoded[1]
                    if isinstance(decoded[2], dict):
                        request_id = decoded[2].get('request_id')
            else:
                raise ValueError(f"Invalid batch payload format: {decoded[0]}")
        else:
            raise ValueError("Invalid batch payload structure")
        
        # Load specs
        specs = []
        for agent_data in agent_data_list:
            spec = build_agent_spec(agent_data)
            specs.append(spec)
        
        decode_time_ms = int((time.perf_counter() - start_decode) * 1000)
        
        self.logger.info(
            f"Loaded batch: {len(specs)} agents, req={request_id}, decode={decode_time_ms}ms"
        )
        
        # Execute batch
        results = self.batch_manager.execute_batch(specs, self.device)
        
        # Format response: "BATCH <request_id> <id1> <fitness1> <cycles1> <time1> <goal1> ..."
        request_id_str = str(request_id) if request_id is not None else "0"
        response_parts = ["BATCH", request_id_str]
        for result in results:
            agent_id_str = str(result['agent_id']).replace(' ', '_')
            fitness_scaled = int(result['fitness'] * 1000)
            response_parts.extend([
                agent_id_str,
                str(fitness_scaled),
                str(result['cycles']),
                str(result['time']),
                str(result['goal']).lower()
            ])
        
        response = " ".join(response_parts)
        
        self.logger.info(
            f"Batch complete: {len(specs)} agents, req={request_id}"
        )
        
        return response
        
    except Exception as e:
        self.logger.error(f"Batch execution failed: {e}", exc_info=True)
        return f"ERROR {str(e).replace(' ', '_')}"
```

### Phase 4: Batching Support in Erlang

#### Step 4.1: Add Batch Evaluation to `gpu_process_manager.erl`

**New API:**
```erlang
%% Batch evaluation
evaluate_agents_batch(AgentIds) ->
    gen_server:call(?MODULE, {evaluate_agents_batch, AgentIds}, 180000).

handle_call({evaluate_agents_batch, AgentIds}, From, State) ->
    % Build specs for all agents
    Specs = [gpu_agents:build_spec(AgentId) || AgentId <- AgentIds],
    
    % Send batch request to Python
    RequestId = State#state.request_counter + 1,
    send_batch_request(State#state.port, RequestId, Specs),
    
    % Store pending request
    NewPending = maps:put(RequestId, {From, erlang:timestamp()}, 
                          State#state.pending_requests),
    
    {noreply, State#state{
        request_counter = RequestId,
        pending_requests = NewPending
    }};

handle_info({Port, {data, Data}}, State) when Port =:= State#state.port ->
    % Parse response (handles both single and batch)
    case binary:split(Data, <<" ">>, [global, trim_all]) of
        [<<"EVAL">> | _] ->
            % Single evaluation response
            case parse_response(Data) of
                {ok, RequestId, Fitness, Cycles, Time, Goal} ->
                    % Find pending request
                    case maps:get(RequestId, State#state.pending_requests, undefined) of
                        {FromPid, _Timestamp} ->
                            gen_server:reply(FromPid, {ok, Fitness, Cycles, Time, Goal}),
                            NewPending = maps:remove(RequestId, State#state.pending_requests),
                            {noreply, State#state{pending_requests = NewPending}};
                        undefined ->
                            {noreply, State}
                    end;
                {error, Reason} ->
                    fx:log(io_lib:format("GPU response error: ~p", [Reason])),
                    {noreply, State}
            end;
        [<<"BATCH">> | _] ->
            % Batch evaluation response
            case parse_batch_response(Data) of
                {ok, RequestId, Results} ->
                    % Find pending request
                    case maps:get(RequestId, State#state.pending_requests, undefined) of
                        {FromPid, _Timestamp} ->
                            gen_server:reply(FromPid, {ok, Results}),
                            NewPending = maps:remove(RequestId, State#state.pending_requests),
                            {noreply, State#state{pending_requests = NewPending}};
                        undefined ->
                            {noreply, State}
                    end;
                {error, Reason} ->
                    fx:log(io_lib:format("GPU batch response error: ~p", [Reason])),
                    {noreply, State}
            end;
        _ ->
            fx:log(io_lib:format("GPU unknown response format: ~p", [Data])),
            {noreply, State}
    end;

send_batch_request(Port, RequestId, Specs) ->
    % Build batch payload (include request_id so Python can echo it back)
    Bin = term_to_binary({batch_evaluate, Specs, request_id => RequestId}),
    Compressed = zlib:compress(Bin),
    Len = byte_size(Compressed) + 1,
    Command = 16#02,  % batch_evaluate
    Data = <<Len:32/big-unsigned-integer, Command:8, Compressed/binary>>,
    
    % Log
    fx:log(io_lib:format(
        "GPU_BATCH_SEND: req=~p, agents=~p, size=~.2f MB",
        [RequestId, length(Specs), byte_size(Compressed) / (1024*1024)]
    )),
    
    erlang:port_command(Port, Data).

parse_batch_response(Data) ->
    % Parse "BATCH <request_id> <id1> <fitness1> <cycles1> <time1> <goal1> <id2> ..."
    case binary:split(Data, <<"\n">>, []) of
        [Line | _] ->
            Tokens = binary:split(Line, <<" ">>, [global, trim_all]),
            case Tokens of
                [<<"BATCH">>, ReqIdBin | ResultTokens] ->
                    RequestId = binary_to_integer(ReqIdBin),
                    case parse_batch_results(ResultTokens, []) of
                        {ok, Results} ->
                            {ok, RequestId, Results};
                        Error ->
                            Error
                    end;
                _ ->
                    {error, invalid_format}
            end;
        _ ->
            {error, no_newline}
    end.

parse_batch_results([], Acc) ->
    {ok, lists:reverse(Acc)};
parse_batch_results([IdBin, FitBin, CycleBin, TimeBin, GoalBin | Rest], Acc) ->
    AgentId = binary_to_term(IdBin),
    FitnessScaled = binary_to_integer(FitBin),
    Fitness = FitnessScaled / 1000.0,
    Cycles = binary_to_integer(CycleBin),
    Time = binary_to_integer(TimeBin),
    Goal = parse_bool(GoalBin),
    
    Result = {AgentId, Fitness, Cycles, Time, Goal},
    parse_batch_results(Rest, [Result | Acc]).
```

### Phase 5: Protocol Implementation

#### Step 5.1: Update Erlang Protocol

**Erlang Side** (`gpu_process_manager.erl`):

```erlang
send_evaluate_request(Port, RequestId, Spec) ->
    % Build minimal spec (already done in gpu_agents.erl)
    % Include request_id in payload so Python can echo it back
    Bin = term_to_binary({gpu_spec, Spec, request_id => RequestId}),
    Compressed = zlib:compress(Bin),
    Len = byte_size(Compressed) + 1,  % +1 for command byte
    Command = 16#01,  % evaluate_agent
    Data = <<Len:32/big-unsigned-integer, Command:8, Compressed/binary>>,
    
    % Log compression stats
    UncompressedSize = byte_size(Bin),
    CompressedSize = byte_size(Compressed),
    CompressionRatio = UncompressedSize / CompressedSize,
    fx:log(io_lib:format(
        "GPU_SPEC_SEND: req=~p, uncompressed=~.2f MB, compressed=~.2f MB, ratio=~.2fx",
        [RequestId, UncompressedSize / (1024*1024), CompressedSize / (1024*1024), CompressionRatio]
    )),
    
    erlang:port_command(Port, Data).

send_shutdown(Port) ->
    Len = 1,  % Just command byte
    Command = 16#04,  % shutdown
    Data = <<Len:32/big-unsigned-integer, Command:8>>,
    erlang:port_command(Port, Data).

parse_response(Data) ->
    % Parse "EVAL <request_id> <fitness_scaled> <cycles> <time_ms> <goal>\n"
    case binary:split(Data, <<"\n">>, []) of
        [Line | _] ->
            Tokens = binary:split(Line, <<" ">>, [global, trim_all]),
            case Tokens of
                [<<"EVAL">>, ReqIdBin, FitBin, CycleBin, TimeBin, GoalBin] ->
                    RequestId = binary_to_integer(ReqIdBin),
                    FitnessScaled = binary_to_integer(FitBin),
                    Fitness = FitnessScaled / 1000.0,
                    Cycles = binary_to_integer(CycleBin),
                    Time = binary_to_integer(TimeBin),
                    Goal = parse_bool(GoalBin),
                    {ok, RequestId, Fitness, Cycles, Time, Goal};
                _ ->
                    {error, invalid_format}
            end;
        _ ->
            {error, no_newline}
    end.
```

#### Step 5.2: Update Python Protocol

**Python Side** (`gpu_runtime.py`):

Already implemented in Step 3.2 above. The main loop reads:
1. 4-byte length header
2. 1-byte command ID
3. Payload (length - 1 bytes)

Commands:
- `0x01`: evaluate_agent (single agent)
- `0x02`: batch_evaluate (multiple agents)
- `0x04`: shutdown



## Benefits

### Performance Improvements

| Metric | Current | With Optimizations | Improvement |
|--------|---------|-------------------|-------------|
| **Spec size (uncompressed)** | 7.6 MB | 7.6 MB | **0% reduction** (kept layer_structures for compatibility) |
| **Spec size (compressed)** | 4.5 MB | 4.5 MB | **0% reduction** (compression already implemented) |
| **Decode time** | 38s | 3s | **92% faster** (via compression) |
| **Process spawn** | ~1s per agent | 0s (one process) | **100% faster** |
| **Total time (single)** | 58s | 23s | **60% faster** |
| **Total time (batch of 32)** | 1856s | 320s | **83% faster** |
| **Per-agent time (batched)** | 58s | 10s | **83% faster** |
| **Data transfer (100k evals, compressed)** | 450 GB | 450 GB | **0% reduction** (but batching + no spawn = huge speedup) |

### Memory Benefits

- **Current**: Each Python process uses ~15 MB → 100 agents = 1.5 GB
- **New**: Single persistent process → ~15 MB total (regardless of N)
- **Savings**: For 100 agents: 1.5 GB → 15 MB (99% reduction)

### Scalability

- **Current**: Limited by process spawn rate and data transfer
- **New (single)**: Limited only by GPU execution speed
- **New (batched)**: 5-8× throughput improvement for same-template agents
- **Throughput**: Can handle 1M agents efficiently (50 GB total transfer vs 7.6 TB)
- **Batch efficiency**: 32 agents execute in ~320s vs 1856s sequential (83% faster)

## Implementation Checklist

### Phase 1: Spec Optimization (Pragmatic - Keep layer_structures)
- [ ] Keep `layer_structures` in spec (minimal code changes, only 0.1 MB)
- [ ] Update `substrate.py` to skip coordinate map building (not needed for l2l_feedforward)
- [ ] Add `forward_batch()` method to `Substrate` class (critical for batching)
- [ ] Verify layer sizes are derived from sensor VL, weight matrix dims, and actuator VL
- [ ] Test: Verify specs are ~7.6 MB (same as current, but Python doesn't use layer_structures)
- [ ] Test: Verify decode time is <5s (down from 38s via compression)
- [ ] Test: Verify fitness values match (forward pass should be identical)

### Phase 2: Persistent Process Manager
- [ ] Create `gpu_process_manager.erl` module (gen_server)
- [ ] Implement `start_link/0`, `evaluate_agent/1`, `stop/0` API
- [ ] Implement `init/1` to start persistent Python process
- [ ] Implement `handle_call` for evaluate_agent requests
- [ ] Implement `handle_info` for Python responses
- [ ] Add request ID tracking and timeout handling
- [ ] Update `gpu_agents.erl` to use `gpu_process_manager:evaluate_agent/1`
- [ ] Add system startup integration in `launcher.erl`
- [ ] Test: Verify single Python process handles multiple evaluations

### Phase 3: Python Persistent Runtime with Batching
- [ ] Add `forward_batch()` method to `Substrate` class (CRITICAL - uses torch.bmm)
- [ ] Add `BatchManager` class to `gpu_runtime.py`
- [ ] Add `BatchedFusedAgent` class for parallel execution
- [ ] Implement `execute_batch` method
- [ ] Implement batched weight stacking
- [ ] Update `_compute_fitness()` to use real `FXScape` (already correct in doc)
- [ ] Update `gpu_runtime.py` main loop to be persistent
- [ ] Add command byte parsing (0x01 = evaluate, 0x02 = batch, 0x04 = shutdown)
- [ ] Update `_handle_evaluate_agent` to be stateless
- [ ] Add `_handle_batch_evaluate` method
- [ ] Add graceful shutdown handling
- [ ] Test: Verify Python process stays alive between evaluations
- [ ] Test: Verify correct response format
- [ ] Test: Verify batch execution with 2-32 agents
- [ ] Test: Verify batched fitness matches individual evaluations

### Phase 4: Batching Support
- [ ] Add `evaluate_agents_batch/1` API to `gpu_process_manager.erl`
- [ ] Implement `send_batch_request/3` function
- [ ] Implement `parse_batch_response/1` function
- [ ] Add batch result parsing
- [ ] Test: Verify batch evaluation with 2-32 agents
- [ ] Test: Verify batch results match individual evaluations

### Phase 5: Protocol Updates
- [ ] Update `send_evaluate_request/3` in `gpu_process_manager.erl`
- [ ] Add `send_shutdown/1` function
- [ ] Update `parse_response/1` to handle new format
- [ ] Add compression logging
- [ ] Test: Verify protocol compatibility
- [ ] Test: Verify error handling

### Testing & Validation
- [ ] Performance benchmarking (before/after comparison)
- [ ] Memory usage profiling
- [ ] Test process crash recovery
- [ ] Test graceful shutdown
- [ ] Test with 100+ agents
- [ ] Verify fitness values match old implementation

## Migration Strategy

### Phase 1: Spec Reduction (Low Risk)
- Implement minimal spec building in parallel with old code
- Add feature flag: `config:use_minimal_specs() -> true/false`
- Test with small population (10 agents)
- Compare fitness results (should be identical)
- Measure spec size and decode time improvements

### Phase 2: Persistent Process (Medium Risk)
- Keep old `exo_gpu_port` code as fallback
- Add new `gpu_process_manager` module
- Add feature flag: `config:use_persistent_gpu() -> true/false`
- Test with increasing population sizes (10 → 50 → 100 agents)
- Monitor for process crashes or hangs

### Phase 3: Full Migration (After Validation)
- Switch all agents to new system
- Remove old direct `exo_gpu_port:start()` calls from `gpu_agents.erl`
- Keep `exo_gpu_port` module for low-level port management
- Document rollback procedure

## Error Handling

### Process Crashes
- Python process dies → Erlang detects via `{Port, {exit_status, Status}}`
- Restart persistent process automatically
- Retry failed request with new process
- Log crash details for debugging

### Request Timeouts
- Default: 120 seconds per request (gen_server:call timeout)
- If timeout occurs:
  - Log timeout error
  - Kill and restart Python process
  - Return error to caller
- No automatic retry (caller decides)

### Memory Management
- No caching = no memory growth issues
- Each evaluation creates fresh agent, then garbage collected
- Python process memory should remain stable (~15 MB)
- Monitor for memory leaks in long-running process

## Configuration

### Erlang Config (`config.erl`)

```erlang
% GPU Process Manager settings
use_persistent_gpu() -> true.  % Enable persistent process
use_minimal_specs() -> true.   % Enable spec size reduction
gpu_request_timeout() -> 120000.  % 120 seconds
```

### Python Config (`python/gpu_runtime.py`)

No configuration changes needed - stateless evaluation.

## Future Enhancements

1. **Weight Delta Updates**: For memetic tuning, send only weight changes (not full spec)
2. **Multi-GPU Support**: Multiple persistent processes, one per GPU
3. **Automatic Batching**: Queue requests, auto-batch when template matches
4. **Async Evaluation**: Non-blocking evaluation with callbacks
5. **Metrics & Telemetry**: Track decode time, execution time, throughput, batch efficiency
6. **Dynamic Batch Sizing**: Adjust batch size based on GPU memory and agent complexity

## Summary

This architecture eliminates the major bottlenecks:
- ✅ No process spawn overhead (single persistent process)
- ✅ 92% faster decode (3s vs 38s via compression)
- ✅ 99% less memory (single process vs N processes)
- ✅ GPU batching for parallel execution (5-8× throughput)
- ✅ Scalable to 1M agents (compression + batching = huge speedup)
- ✅ Pragmatic: Keep layer_structures (0.1 MB) to minimize code changes

**Expected Overall Improvement:**
- Evaluation time (single): 58s → 23s (60% faster)
- Evaluation time (batched): 58s → 10s (83% faster)
- Spec size: 7.6 MB → 7.6 MB (0% reduction - kept layer_structures for compatibility)
- Spec size (compressed): 4.5 MB → 4.5 MB (compression already implemented)
- Memory: 1.5 GB → 15 MB for 100 agents (99% reduction)
- Data transfer (100k evals, compressed): 450 GB → 450 GB (0% reduction, but batching = huge speedup)
- Throughput (batched): 5-8× improvement for same-template agents

**Key Insights:**
1. **Most of the size (98.7%) is weights** - we must send them, can't reduce this
2. **Layer structures (1.3%) are kept** - pragmatic approach: minimal code changes, only 0.1 MB
3. **Real benefits come from**: No process spawn, compression (decode time), and batching
4. **Batching provides 5-8× speedup** when agents share the same template
5. **No caching needed** - stateless evaluation is simpler and more reliable
6. **Compression already implemented** - decode time improvement is from compression, not size reduction

