-module(gpu_spec_storage).
-compile(export_all).
-include("records.hrl").

-define(SPEC_DIR, "../data/gpu_specs/").
-define(TTL_SECONDS, 3600).  % 1 hour default TTL

%% ============================================================================
%% Initialization
%% ============================================================================

init() ->
	ensure_dir(),
	create_ets_table(),
	spawn_cleanup_process(),
	ok.

ensure_dir() ->
	Dir = ?SPEC_DIR,
	case filelib:is_dir(Dir) of
		true -> ok;
		false -> filelib:ensure_dir(filename:join(Dir, "dummy"))
	end.

create_ets_table() ->
	case ets:whereis(gpu_spec_cache) of
		undefined ->
			ets:new(gpu_spec_cache, [named_table, public, set]);
		_ -> ok
	end.

spawn_cleanup_process() ->
	spawn(fun cleanup_loop/0).

cleanup_loop() ->
	timer:sleep(600000),  % Check every 10 minutes
	cleanup_old_specs(?TTL_SECONDS),
	cleanup_loop().

%% ============================================================================
%% Spec Persistence
%% ============================================================================

persist_spec(SpecId, Spec) ->
	SpecIdString = spec_id_to_string(SpecId),
	Filepath = spec_file_path(SpecId),
	try
		% Store in ETS cache
		ets:insert(gpu_spec_cache, {SpecId, Spec}),
		% Store to filesystem
		Bin = term_to_binary(Spec),
		file:write_file(Filepath, Bin),
		qlog:gpu_timing(io_lib:format("STORAGE | persisted spec_id=~s", [SpecIdString])),
		ok
	catch
		Class:Reason ->
			qlog:gpu_timing(io_lib:format("STORAGE | persist failed spec_id=~s error=~p:~p", [SpecIdString, Class, Reason])),
			{error, {Class, Reason}}
	end.

retrieve_spec(SpecId) ->
	case ets:lookup(gpu_spec_cache, SpecId) of
		[{SpecId, Spec}] ->
			{ok, Spec};
		[] ->
			retrieve_from_filesystem(SpecId)
	end.

retrieve_from_filesystem(SpecId) ->
	Filepath = spec_file_path(SpecId),
	SpecIdString = spec_id_to_string(SpecId),
	case file:read_file(Filepath) of
		{ok, Bin} ->
			try
				Spec = binary_to_term(Bin),
				% Cache in ETS for next time
				ets:insert(gpu_spec_cache, {SpecId, Spec}),
				{ok, Spec}
			catch
				Class:Reason ->
					qlog:gpu_timing(io_lib:format("STORAGE | decode failed spec_id=~s error=~p:~p", [SpecIdString, Class, Reason])),
					{error, {decode_failed, Class, Reason}}
			end;
		{error, enoent} ->
			{error, spec_not_found};
		{error, Reason} ->
			qlog:gpu_timing(io_lib:format("STORAGE | read failed spec_id=~s error=~p", [SpecIdString, Reason])),
			{error, Reason}
	end.

%% ============================================================================
%% Spec ID String Conversion
%% ============================================================================

spec_id_to_string({AgentId, {MegaSecs, Secs, MicroSecs}, Attempt, UniqueId}) ->
	{A, _} = AgentId,
	Filename = io_lib:format("agent_~p_eval_~p_~p_~p_att_~p_uid_~p.erl", 
		[A, MegaSecs, Secs, MicroSecs, Attempt, UniqueId]),
	lists:flatten(Filename).

spec_file_path(SpecId) ->
	Filename = spec_id_to_string(SpecId),
	filename:join(?SPEC_DIR, Filename).

%% ============================================================================
%% Cleanup
%% ============================================================================

cleanup_old_specs(TTLSeconds) ->
	Now = erlang:system_time(second),
	Cutoff = Now - TTLSeconds,
	cleanup_ets(Cutoff),
	cleanup_filesystem(Cutoff).

cleanup_ets(Cutoff) ->
	Fun = fun({SpecId, _Spec}, Acc) ->
		case extract_timestamp(SpecId) of
			{ok, Timestamp} ->
				case Timestamp < Cutoff of
					true ->
						ets:delete(gpu_spec_cache, SpecId),
						Acc + 1;
					false -> Acc
				end;
			error -> Acc
		end
	end,
	Deleted = ets:foldl(Fun, 0, gpu_spec_cache),
	case Deleted > 0 of
		true -> qlog:gpu_timing(io_lib:format("STORAGE | cleanup ETS deleted=~p", [Deleted]));
		false -> ok
	end.

cleanup_filesystem(Cutoff) ->
	Dir = ?SPEC_DIR,
	case file:list_dir(Dir) of
		{ok, Files} ->
			Fun = fun(Filename) ->
				Filepath = filename:join(Dir, Filename),
				case filelib:last_modified(Filepath) of
					0 -> ok;  % Error or file doesn't exist
					ModTime ->
						case ModTime < Cutoff of
							true -> file:delete(Filepath);
							false -> ok
						end
				end
			end,
			lists:foreach(Fun, Files),
			ok;
		{error, _} -> ok
	end.

extract_timestamp({_AgentId, {MegaSecs, Secs, _MicroSecs}, _Attempt, _UniqueId}) ->
	% Convert erlang timestamp to unix timestamp (approx)
	UnixTimestamp = MegaSecs * 1000000 + Secs,
	{ok, UnixTimestamp};
extract_timestamp(_) ->
	error.

