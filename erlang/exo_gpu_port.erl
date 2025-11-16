-module(exo_gpu_port).
-compile(export_all).

start() ->
	Python = get_python_executable(),
	case filelib:is_file(Python) of
		false ->
			{error, {python3_not_found, Python}};
		true ->
			start_with_python(Python)
	end.

get_python_executable() ->
	%% Try config first (virtual environment), fallback to system python3
	ConfigPython = config:python_executable(),
	case filelib:is_file(ConfigPython) of
		true ->
			ConfigPython;
		false ->
			case os:find_executable("python3") of
				false -> "python3";  %% Last resort
				SystemPython -> SystemPython
			end
	end.

start_with_python(Python) ->
	Script = script_path(),
	case filelib:is_file(Script) of
		true ->
			Port =
				open_port(
					{spawn_executable, Python},
					[{args, [Script]}, binary, exit_status]
				),
			{ok, Port};
		false ->
			{error, {script_not_found, Script}}
	end.

send_spec(Port, Spec) ->
	Bin = term_to_binary({gpu_spec, Spec}),
	Len = byte_size(Bin),
	Data = <<Len:32/big-unsigned-integer, Bin/binary>>,
	case erlang:port_command(Port, Data) of
		true -> ok;
		false -> {error, port_command_failed}
	end.

await_eval(Port) ->
	await_eval(Port, <<>>).

await_eval(Port, Acc) ->
	receive
		{Port, {data, Data}} ->
			NewAcc = <<Acc/binary, Data/binary>>,
			case parse_eval(NewAcc) of
				{ok, Result} ->
					{ok, Result};
				more ->
					await_eval(Port, NewAcc);
				{error, _} = Error ->
					Error
			end;
		{Port, closed} ->
			await_eval(Port, Acc);
		{Port, {exit_status, Status}} ->
			case Status of
				0 ->
					await_eval(Port, Acc);
				_ ->
					{error, {exit_status, Status}}
			end;
		{'EXIT', Port, Reason} ->
			{error, Reason}
	after 5000 ->
		{error, timeout}
	end.

stop(Port) when is_port(Port) ->
	catch erlang:port_close(Port),
	ok;
stop(_Other) ->
	ok.

parse_eval(Bin) ->
	case binary:split(Bin, <<$\n>>, []) of
		[_Line] ->
			more;
		[Line, _Rest] ->
			parse_eval_line(Line)
	end.

parse_eval_line(Line) ->
	Tokens0 = binary:split(Line, <<" ">>, [global, trim_all]),
	Tokens = [T || T <- Tokens0, T =/= <<>>],
	case Tokens of
		[<<"EVAL">>, FitBin, CycleBin, TimeBin, GoalBin] ->
			with_int(FitBin,
				fun(FitnessScaled) ->
					%% Convert scaled integer (fitness * 1000) back to float
					Fitness = FitnessScaled / 1000.0,
					with_int(CycleBin,
						fun(Cycles) ->
							with_int(TimeBin,
								fun(Time) ->
									with_bool(GoalBin,
										fun(Goal) ->
											{ok, {Fitness, Cycles, Time, Goal}}
										end)
								end)
						end)
				end);
		_ ->
			{error, invalid_payload}
	end.

with_int(Bin, Fun) ->
	try Fun(binary_to_integer(Bin))
	catch
		error:_ ->
			{error, invalid_integer}
	end.

with_bool(Bin, Fun) ->
	case to_lower(Bin) of
		<<"true">> ->
			Fun(true);
		<<"false">> ->
			Fun(false);
		_ ->
			{error, invalid_boolean}
	end.

to_lower(Bin) when is_binary(Bin) ->
	list_to_binary(string:lowercase(binary_to_list(Bin)));
to_lower(List) when is_list(List) ->
	list_to_binary(string:lowercase(List)).
script_path() ->
	BeamPath = code:which(?MODULE),
	%% Find the absolute ebin directory where this module was loaded
	EbinDir = find_ebin_dir(BeamPath),
	ErlangDir = filename:dirname(EbinDir),
	%% ErlangDir: .../hyperneat_mps3/erlang (absolute path)
	ProjectRoot = filename:dirname(ErlangDir),
	%% ProjectRoot: .../hyperneat_mps3 (absolute path)
	ScriptPath = filename:join([ProjectRoot, "python", "gpu_runtime.py"]),
	%% Ensure absolute path
	case filename:pathtype(ScriptPath) of
		absolute -> ScriptPath;
		_ -> filename:absname(ScriptPath)
	end.

find_ebin_dir(BeamPath) ->
	%% code:which might return "./exo_gpu_port.beam" or absolute path
	%% Check code path to find the actual ebin directory
	CodePath = code:get_path(),
	case find_ebin_in_path(BeamPath, CodePath) of
		Found when is_list(Found) ->
			%% Ensure absolute path
			case filename:pathtype(Found) of
				absolute -> Found;
				_ -> filename:absname(Found)
			end;
		_ ->
			%% Fallback: try to parse from BeamPath directly
			case filename:pathtype(BeamPath) of
				relative ->
					%% Relative path like "./exo_gpu_port.beam" - get cwd and append ebin
					case file:get_cwd() of
						{ok, Cwd} -> filename:join([Cwd, "ebin"]);
						_ -> "./ebin"  % Last resort
					end;
				_ ->
					%% Absolute path - extract directory
					filename:dirname(BeamPath)
			end
	end.

find_ebin_in_path(BeamPath, [Path | Rest]) ->
	%% Check if beam file exists in this path
	BeamFile = filename:join([Path, filename:basename(BeamPath)]),
	case filelib:is_file(BeamFile) of
		true -> Path;
		false -> find_ebin_in_path(BeamPath, Rest)
	end;
find_ebin_in_path(_BeamPath, []) ->
	%% Not found in code path
	not_found.

