-module(gpu_port).
-compile(export_all).

-record(state, {
	port,
	pending_requests = #{}  % SpecId -> {AgentId, From, SentAtMs}
}).

%% ============================================================================
%% Public API
%% ============================================================================

start() ->
	Python = get_python_executable(),
	Script = script_path(),
	qlog:gpu_timing(io_lib:format("GPU_PORT | starting: python=~s script=~s", [Python, Script])),
	
	case start_with_python(Python, Script) of
		{ok, Port} ->
			State = #state{port = Port},
			case whereis(gpu_port) of
				undefined ->
					% Start port loop first to capture any early messages
					% Then perform handshake
					Pid = spawn(fun() -> 
						link(Port),
						timer:sleep(100),  % Small delay to let Python start
						handshake(Port),
						port_loop(State) 
					end),
					erlang:port_connect(Port, Pid),
					qlog:gpu_timing(io_lib:format("GPU_PORT | transferred port control to ~p", [Pid])),
					case catch register(gpu_port, Pid) of
						true ->
							qlog:gpu_timing(io_lib:format("GPU_PORT | registered: ~p", [Pid])),
							{ok, Pid};
						{'EXIT', {badarg, _}} ->
							% Another gpu_port registered first; shut this one down and reuse existing
							qlog:gpu_timing(io_lib:format("GPU_PORT | registration failed, already registered", [])),
							catch erlang:port_close(Port),
							Pid ! stop,
							case whereis(gpu_port) of
								undefined -> {error, already_registered};
								Existing -> {ok, Existing}
							end;
						Other ->
							qlog:gpu_timing(io_lib:format("GPU_PORT | unexpected register result: ~p", [Other])),
							{ok, Pid}
					end;
				ExistingPid ->
					{ok, ExistingPid}
			end;
		Error -> 
			Error
	end.

register_pending(SpecIdString, AgentId, From) ->
	case whereis(gpu_port) of
		Pid when is_pid(Pid) ->
			Pid ! {register_pending, SpecIdString, AgentId, From},
			ok;
		_ ->
			error
	end.

send_spec_id(PortPid, SpecId, AgentId) ->
	PortPid ! {send_spec_id, SpecId, AgentId},
	ok.

%% ============================================================================
%% Handshake
%% ============================================================================

handshake(Port) ->
	% Plain text protocol - send "HANDSHAKE\n", expect "ACK\n"
	% First, drain any early messages (like PYTHON_STARTED)
	handshake_drain_early_messages(Port),
	
	% Now send handshake
	timer:sleep(100),  % Small delay
	Msg = "HANDSHAKE\n",
	qlog:gpu_timing(io_lib:format("GPU_PORT | sending handshake", [])),
	erlang:port_command(Port, list_to_binary(Msg)),
	
	% Use same accumulation pattern as exo_gpu_port:await_eval
	handshake_receive(Port, <<>>).

handshake_drain_early_messages(Port) ->
	% Drain any early messages from Python (like PYTHON_STARTED)
	% Use non-blocking receive to avoid missing handshake response
	receive
		{Port, {data, Data}} ->
			Response = binary_to_list(Data),
			qlog:gpu_timing(io_lib:format("GPU_PORT | drained early message: ~s", [Response])),
			handshake_drain_early_messages(Port)  % Continue draining
	after 0 ->
		% No messages waiting - done draining
		ok
	end.

handshake_receive(Port, Acc) ->
	receive
		{Port, {data, Data}} ->
			qlog:gpu_timing(io_lib:format("GPU_PORT | handshake_receive got data: ~p (~s)", [Data, binary_to_list(Data)])),
			% Accumulate data (match exo_gpu_port pattern)
			NewAcc = <<Acc/binary, Data/binary>>,
			% Check for complete line (match exo_gpu_port:parse_eval pattern)
			case binary:split(NewAcc, <<$\n>>, []) of
				[_Line] ->
					% Only one element = no newline yet, need more data
					qlog:gpu_timing(io_lib:format("GPU_PORT | handshake accumulating, so far: ~p", [NewAcc])),
					handshake_receive(Port, NewAcc);
				[Line, _Rest] ->
					% Found newline = complete line received
					Response = binary_to_list(Line),
					qlog:gpu_timing(io_lib:format("GPU_PORT | handshake ACK: ~s", [Response])),
					case string:trim(Response, trailing, "\r") of
						"ACK" -> ok;
						"PYTHON_STARTED" -> 
							% Python startup message, ignore and keep waiting for ACK
							qlog:gpu_timing(io_lib:format("GPU_PORT | received PYTHON_STARTED, continuing wait for ACK", [])),
							handshake_receive(Port, <<>>);
						Other -> 
							qlog:gpu_timing(io_lib:format("GPU_PORT | unexpected handshake response: ~s", [Other])),
							handshake_receive(Port, <<>>)
					end;
				_ ->
					% Multiple lines or unexpected format
					qlog:gpu_timing(io_lib:format("GPU_PORT | handshake unexpected split result: ~p", [NewAcc])),
					handshake_receive(Port, NewAcc)
			end;
		{Port, closed} ->
			qlog:gpu_timing(io_lib:format("GPU_PORT | port closed during handshake", [])),
			handshake_receive(Port, Acc);
		{Port, {exit_status, Status}} ->
			qlog:gpu_timing(io_lib:format("GPU_PORT | port exit status during handshake: ~p", [Status])),
			handshake_receive(Port, Acc);
		{'EXIT', Port, Reason} ->
			qlog:gpu_timing(io_lib:format("GPU_PORT | port exit during handshake: ~p", [Reason])),
			ok;
		Other ->
			qlog:gpu_timing(io_lib:format("GPU_PORT | handshake unexpected: ~p", [Other])),
			handshake_receive(Port, Acc)
	after 5000 ->
		qlog:gpu_timing(io_lib:format("GPU_PORT | handshake timeout, accumulated: ~p", [Acc])),
		ok
	end.

%% ============================================================================
%% Port Loop
%% ============================================================================

port_loop(State) ->
	Port = State#state.port,
	receive
		{register_pending, SpecId, AgentId, From} ->
			SentAt = erlang:monotonic_time(millisecond),
			qlog:gpu_timing(io_lib:format("GPU_PORT_PENDING | spec_id=~s agent=~p sent_ms=~p", [SpecId, AgentId, SentAt])),
			NewPending = maps:put(SpecId, {AgentId, From, SentAt}, State#state.pending_requests),
			port_loop(State#state{pending_requests = NewPending});
		
		{send_spec_id, SpecId, AgentId} ->
			send_eval(SpecId, AgentId, Port),
			port_loop(State);
		
		{Port, {data, Data}} ->
			% Raw binary mode - data arrives as binary
			% May contain complete lines or partial data
			qlog:gpu_timing(io_lib:format("GPU_PORT | port_loop received data: ~p", [Data])),
			process_response(Data, State);
		
		{Port, closed} ->
			qlog:gpu_timing(io_lib:format("GPU_PORT | port closed", [])),
			port_loop(State);
		
		{'EXIT', Port, Reason} ->
			qlog:gpu_timing(io_lib:format("GPU_PORT | port exit: ~p", [Reason])),
			port_loop(State);
		
		stop ->
			ok;
		
		Other ->
			qlog:gpu_timing(io_lib:format("GPU_PORT | unexpected: ~p", [Other])),
			port_loop(State)
	end.

%% ============================================================================
%% Sending
%% ============================================================================

send_eval(SpecId, AgentId, Port) ->
	SpecIdString = gpu_spec_storage:spec_id_to_string(SpecId),
	AgentIdString = io_lib:format("~p", [AgentId]),
	Message = io_lib:format("EVAL ~s ~s\n", [SpecIdString, AgentIdString]),
	qlog:gpu_timing(io_lib:format("GPU_PORT_SEND | spec_id=~s agent=~p", [SpecIdString, AgentId])),
	erlang:port_command(Port, list_to_binary(Message)).

%% ============================================================================
%% Receiving
%% ============================================================================

process_response(Data, State) ->
	% Match exo_gpu_port pattern: accumulate until complete line, then parse
	% Data might be partial or complete - need to check for newline
	case binary:split(Data, <<$\n>>, []) of
		[_Line] ->
			% No newline yet - incomplete data (shouldn't happen in port_loop, but handle it)
			qlog:gpu_timing(io_lib:format("GPU_PORT | incomplete response (no newline): ~p", [Data])),
			port_loop(State);
		[Line, _Rest] ->
			% Complete line received - parse it
			LineStr = binary_to_list(Line),
			qlog:gpu_timing(io_lib:format("GPU_PORT | raw response: ~s", [LineStr])),
			Tokens = string:tokens(LineStr, " \t\n"),
			
			case Tokens of
				["RESULT", SpecId, _AgentId, FitStr, CycleStr, TimeStr, GoalStr] ->
					handle_result(SpecId, FitStr, CycleStr, TimeStr, GoalStr, State);
				["ERROR", SpecId, _AgentId, _ErrorMsg] ->
					% Python sends: ERROR spec_id agent_id error_message (4 tokens)
					handle_error(SpecId, State);
				_ ->
					qlog:gpu_timing(io_lib:format("GPU_PORT | invalid response: ~s (tokens: ~p)", [LineStr, Tokens])),
					port_loop(State)
			end;
		_ ->
			% Multiple lines or unexpected format
			qlog:gpu_timing(io_lib:format("GPU_PORT | unexpected response format: ~p", [Data])),
			port_loop(State)
	end.

handle_result(SpecId, FitStr, CycleStr, TimeStr, GoalStr, State) ->
	try
		Fitness = list_to_integer(FitStr) / 1000.0,
		Cycles = list_to_integer(CycleStr),
		Time = list_to_integer(TimeStr),
		Goal = parse_bool(GoalStr),
		NowMs = erlang:monotonic_time(millisecond),
		
		case maps:find(SpecId, State#state.pending_requests) of
			{ok, {AgentId, From}} ->
				SentAt = NowMs,
				Latency = NowMs - SentAt,
				qlog:gpu_timing(io_lib:format("GPU_PORT_RESULT | spec_id=~s agent=~p fit=~p cycles=~p time_ms=~p latency_ms=~p goal=~p", [SpecId, AgentId, Fitness, Cycles, Time, Latency, Goal])),
				From ! {gpu_result, ok, Fitness, Cycles, Time, Goal},
				NewPending = maps:remove(SpecId, State#state.pending_requests),
				port_loop(State#state{pending_requests = NewPending});
			{ok, {AgentId, From, SentAt}} ->
				Latency = NowMs - SentAt,
				qlog:gpu_timing(io_lib:format("GPU_PORT_RESULT | spec_id=~s agent=~p fit=~p cycles=~p time_ms=~p latency_ms=~p goal=~p", [SpecId, AgentId, Fitness, Cycles, Time, Latency, Goal])),
				From ! {gpu_result, ok, Fitness, Cycles, Time, Goal},
				NewPending = maps:remove(SpecId, State#state.pending_requests),
				port_loop(State#state{pending_requests = NewPending});
			error ->
				qlog:gpu_timing(io_lib:format("GPU_PORT | unknown spec_id: ~s", [SpecId])),
				port_loop(State)
		end
	catch
		Class:Reason ->
			qlog:gpu_timing(io_lib:format("GPU_PORT | parse error: ~p:~p", [Class, Reason])),
			port_loop(State)
	end.

handle_error(SpecId, State) ->
	NowMs = erlang:monotonic_time(millisecond),
	case maps:find(SpecId, State#state.pending_requests) of
		{ok, {AgentId, From}} ->
			qlog:gpu_timing(io_lib:format("GPU_PORT_ERROR | spec_id=~s agent=~p latency_ms=~p", [SpecId, AgentId, 0])),
			From ! {gpu_result, error, -1000, 0, 0, false},
			NewPending = maps:remove(SpecId, State#state.pending_requests),
			port_loop(State#state{pending_requests = NewPending});
		{ok, {AgentId, From, SentAt}} ->
			Latency = NowMs - SentAt,
			qlog:gpu_timing(io_lib:format("GPU_PORT_ERROR | spec_id=~s agent=~p latency_ms=~p", [SpecId, AgentId, Latency])),
			From ! {gpu_result, error, -1000, 0, 0, false},
			NewPending = maps:remove(SpecId, State#state.pending_requests),
			port_loop(State#state{pending_requests = NewPending});
		error ->
			port_loop(State)
	end.

parse_bool("true") -> true;
parse_bool("True") -> true;
parse_bool("TRUE") -> true;
parse_bool(_) -> false.

%% ============================================================================
%% Port Management
%% ============================================================================

start_with_python(Python, Script) ->
	case filelib:is_file(Script) of
		true ->
			% Match exo_gpu_port.erl working implementation EXACTLY:
			% [{args, [Script]}, binary, exit_status]
			% Note: Without use_stdio, stdout/stderr are still captured by default
			% Python sends plain text newline-terminated responses
			% Erlang sends plain text newline-terminated commands
			Port = open_port({spawn_executable, Python}, [
				{args, ["-u", Script]}, 
				binary, 
				exit_status,
				use_stdio  % Explicitly use stdin/stdout - might be needed for reliability
			]),
			{ok, Port};
		false ->
			{error, {script_not_found, Script}}
	end.

get_python_executable() ->
	ConfigPython = config:python_executable(),
	case filelib:is_file(ConfigPython) of
		true -> ConfigPython;
		false ->
			case os:find_executable("python3") of
				false -> "python3";
				SystemPython -> SystemPython
			end
	end.

script_path() ->
	BeamPath = code:which(?MODULE),
	EbinDir = filename:dirname(BeamPath),
	ErlangDir = filename:dirname(EbinDir),
	ProjectRoot = filename:dirname(ErlangDir),
	ScriptPath = filename:join([ProjectRoot, "python", "gpu_runtime.py"]),
	AbsPath = case filename:pathtype(ScriptPath) of
		absolute -> ScriptPath;
		_ -> filename:absname(ScriptPath)
	end,
	% Verify path exists, try alternative if not
	case filelib:is_file(AbsPath) of
		true -> AbsPath;
		false ->
			% Try with hyperneat_mps3 in path
			AltPath = filename:join([ProjectRoot, "hyperneat_mps3", "python", "gpu_runtime.py"]),
			case filelib:is_file(AltPath) of
				true -> AltPath;
				false ->
					% Last resort: hardcoded path
					"/Users/qendrim/Documents/OSXcode/HyperNeat_Test1/hyperneat_mps3/python/gpu_runtime.py"
			end
	end.
