-module(exoself).
-compile(export_all).
-include("records.hrl").

-record(gpu_state, {
	agent_id,
	pm_pid,
	specie_id,
	opmode,
	generation,
	max_attempts,
	attempt = 1,
	highest_fitness = -1,
	rng_seed,
	spec
}).

%%%===================================================================
%%% Public API
%%%===================================================================

start(Agent_Id) ->
	case whereis(monitor) of
		undefined ->
			io:format("start(Agent_Id):: 'monitor' is not registered~n");
		PId ->
			start(Agent_Id, PId, gt)
	end.

start(Agent_Id, PM_PId) ->
	start(Agent_Id, PM_PId, gt).

start(Agent_Id, PM_PId, OpMode) ->
	spawn(exoself, prep, [Agent_Id, PM_PId, OpMode]).

%%%===================================================================
%%% GPU preparation
%%%===================================================================

prep(Agent_Id, PM_PId, OpMode) ->
	Seed = now(),
	random:seed(Seed),
	Agent = genotype:dirty_read({agent, Agent_Id}),
	case Agent#agent.encoding_type of
		substrate ->
			ok;
		Other ->
			error_logger:error_msg("exoself: unsupported encoding ~p for agent ~p~n", [Other, Agent_Id]),
			exit({unsupported_encoding, Other})
	end,
	Cx = genotype:dirty_read({cortex, Agent#agent.cx_id}),
	Substrate = genotype:dirty_read({substrate, Agent#agent.substrate_id}),
	SIds = Cx#cortex.sensor_ids,
	NIds = Cx#cortex.neuron_ids,
	AIds = Cx#cortex.actuator_ids,
	SensorRecords = [genotype:dirty_read({sensor, SId}) || SId <- SIds],
	ActuatorRecords = [genotype:dirty_read({actuator, AId}) || AId <- AIds],
	SensorsInfo = [sensor_info(S) || S <- SensorRecords],
	ActuatorsInfo = [actuator_info(A) || A <- ActuatorRecords],
	CPP_Ids = Substrate#substrate.cpp_ids,
	CEP_Ids = Substrate#substrate.cep_ids,
	TuningInfo = tuning_info(Agent, NIds),
	NeuronRecords = [genotype:dirty_read({neuron, NId}) || NId <- NIds],
	NeuronsInfo = [neuron_meta(N) || N <- NeuronRecords],
	Connections = build_connection_spec(Substrate, Agent, SensorRecords, ActuatorRecords, CPP_Ids, CEP_Ids, NIds),
	Spec = #{
		spec_version => <<"v1">>,
		agent => #{
			id => Agent_Id,
			generation => Agent#agent.generation,
			specie_id => Agent#agent.specie_id,
			opmode => OpMode
		},
		rng_seed => Seed,
		ids => #{
			sensors => SIds,
			neurons => NIds,
			actuators => AIds,
			cpp => CPP_Ids,
			cep => CEP_Ids
		},
		substrate => #{
			id => Substrate#substrate.id,
			densities => Substrate#substrate.densities,
			plasticity => Substrate#substrate.plasticity,
			linkform => Substrate#substrate.linkform
		},
		sensors => SensorsInfo,
		actuators => ActuatorsInfo,
		neurons => NeuronsInfo,
		connections => Connections,
		tuning => TuningInfo
	},
	log_gpu_spec(Spec),
	self() ! fake_evaluation(),
	State = #gpu_state{
		agent_id = Agent_Id,
		pm_pid = PM_PId,
		specie_id = Agent#agent.specie_id,
		opmode = OpMode,
		generation = Agent#agent.generation,
		max_attempts = maps:get(max_attempts, TuningInfo, 1),
		rng_seed = Seed,
		spec = Spec
	},
	loop(State).

%%%===================================================================
%%% Helper constructors
%%%===================================================================

sensor_info(SId) ->
	S = SId,
	#{
		id => S#sensor.id,
		name => S#sensor.name,
		type => S#sensor.type,
		vl => S#sensor.vl,
		parameters => S#sensor.parameters,
		scape => S#sensor.scape,
		fanout_ids => S#sensor.fanout_ids
	}.

actuator_info(AId) ->
	A = AId,
	#{
		id => A#actuator.id,
		name => A#actuator.name,
		type => A#actuator.type,
		vl => A#actuator.vl,
		parameters => A#actuator.parameters,
		scape => A#actuator.scape,
		fanin_ids => A#actuator.fanin_ids
	}.

neuron_meta(N) ->
	#{
		id => N#neuron.id,
		activation => N#neuron.af,
		plasticity => N#neuron.pf,
		aggregation => N#neuron.aggr_f,
		input_ids => [Id || {Id, _Weights} <- N#neuron.input_idps],
		output_ids => N#neuron.output_ids,
		modulation_input_ids => [Id || {Id, _Weights} <- N#neuron.input_idps_modulation],
		ro_ids => N#neuron.ro_ids
	}.

tuning_info(Agent, NIds) ->
	{TuningDurationFunction, Parameter} = Agent#agent.tuning_duration_f,
	MaxAttempts = tuning_duration:TuningDurationFunction(Parameter, NIds, Agent#agent.generation),
	#{
		max_attempts => MaxAttempts,
		tuning_selection_f => Agent#agent.tuning_selection_f,
		tuning_duration_f => Agent#agent.tuning_duration_f,
		annealing_parameter => Agent#agent.annealing_parameter,
		perturbation_range => Agent#agent.perturbation_range
	}.

fake_evaluation() ->
	Fitness = 99 + random:uniform(301),
	Cycles = 10 + random:uniform(90),
	Time = 50 + random:uniform(450),
	{self(), evaluation_completed, Fitness, Cycles, Time, true}.

log_gpu_spec(Spec) ->
	fx:log(io_lib:format("GPU_SPEC_V1: ~p~n", [summarize_spec(Spec)])).

%%%===================================================================
%%% GPU loop
%%%===================================================================

loop(State = #gpu_state{}) ->
	receive
		{_From, evaluation_completed, Fitness, Cycles, Time, GoalReachedFlag} ->
			handle_evaluation(State, Fitness, Cycles, Time, GoalReachedFlag)
	end.

handle_evaluation(State, Fitness, Cycles, Time, GoalReachedFlag) ->
	Agent = genotype:dirty_read({agent, State#gpu_state.agent_id}),
	genotype:write(Agent#agent{fitness = Fitness}),
	gen_server:cast(State#gpu_state.pm_pid, {self(), evaluations, State#gpu_state.specie_id, 1, Cycles, Time}),
	case GoalReachedFlag of
		true ->
			gen_server:cast(State#gpu_state.pm_pid, {State#gpu_state.agent_id, goal_reached});
		_ ->
			ok
	end,
	gen_server:cast(State#gpu_state.pm_pid, {State#gpu_state.agent_id, terminated, Fitness}),
	ok.

%%%===================================================================
%%% Connection harvesting
%%%===================================================================

build_connection_spec(Substrate, Agent, SensorRecords, ActuatorRecords, CPP_Ids, CEP_Ids, NIds) ->
	Densities = Substrate#substrate.densities,
	LinkForm = Substrate#substrate.linkform,
	case LinkForm of
		l2l_feedforward ->
			SubstrateLayers = substrate:create_substrate(SensorRecords, Densities, ActuatorRecords, LinkForm),
			Pairs = enumerate_feedforward_pairs(SubstrateLayers),
			case harvest_feedforward_weights(Pairs, Agent, CPP_Ids, CEP_Ids, NIds) of
				{ok, WeightedPairs} ->
					#{status => ready, pairs => WeightedPairs, total => length(WeightedPairs)};
				{error, Reason} ->
					fx:log(io_lib:format("GPU_SPEC harvest failed: ~p~n", [Reason])),
					#{status => harvest_failed, reason => Reason, pairs => Pairs, total => length(Pairs)}
			end;
		_ ->
			#{status => unsupported_linkform, linkform => LinkForm}
	end.

enumerate_feedforward_pairs([_SingleLayer]) ->
	[];
enumerate_feedforward_pairs(Layers) ->
	enumerate_feedforward_pairs(Layers, 0, []).

enumerate_feedforward_pairs([PrevLayer, CurrLayer | Rest], Depth, Acc) ->
	FromCoords = [Coord || {Coord, _, _} <- PrevLayer],
	ToCoords = [Coord || {Coord, _, _} <- CurrLayer],
	LayerPairs = [{Depth, Depth + 1, FromCoord, ToCoord} || FromCoord <- FromCoords, ToCoord <- ToCoords],
	enumerate_feedforward_pairs([CurrLayer | Rest], Depth + 1, LayerPairs ++ Acc);
enumerate_feedforward_pairs([_LastLayer], _Depth, Acc) ->
	Acc.

summarize_spec(Spec) ->
	Connections = maps:get(connections, Spec, undefined),
	SummaryConnections = case Connections of
		#{pairs := Pairs} ->
			#{status => maps:get(status, Connections, enumerated),
			  total => maps:get(total, Connections, length(Pairs)),
			  sample => lists:sublist(Pairs, min(5, length(Pairs)))};
		Other ->
			Other
	end,
	Spec#{connections := SummaryConnections}.

%%%===================================================================
%%% Weight harvest helpers
%%%===================================================================

harvest_feedforward_weights(Pairs, Agent, CPP_Ids, CEP_Ids, NIds) ->
	case Pairs of
		[] ->
			{ok, []};
		_ ->
			try
				IdsNPIds = ets:new(idsNpids, [set, private]),
				try
					spawn_cerebral_units(IdsNPIds, substrate_cpp, CPP_Ids),
					spawn_cerebral_units(IdsNPIds, substrate_cep, CEP_Ids),
					spawn_cerebral_units(IdsNPIds, neuron, NIds),
					link_substrate_cpp(CPP_Ids, IdsNPIds, self()),
					link_substrate_cep(CEP_Ids, IdsNPIds, self()),
					link_neurons(NIds, IdsNPIds, Agent#agent.heredity_type),
					CPP_PIds = [lookup_pid(IdsNPIds, Id) || Id <- CPP_Ids],
					CEP_PIds = [lookup_pid(IdsNPIds, Id) || Id <- CEP_Ids],
					WeightedPairs = [harvest_pair(Pair, CPP_PIds, CEP_PIds) || Pair <- Pairs],
					terminate_units(CPP_PIds),
					terminate_units(CEP_PIds),
					terminate_units([lookup_pid(IdsNPIds, Id) || Id <- NIds]),
					{ok, WeightedPairs}
				catch
					Class:Reason ->
						terminate_units([lookup_pid(IdsNPIds, Id) || Id <- CPP_Ids]),
						terminate_units([lookup_pid(IdsNPIds, Id) || Id <- CEP_Ids]),
						terminate_units([lookup_pid(IdsNPIds, Id) || Id <- NIds]),
						{error, {Class, Reason}}
				after
					catch ets:delete(IdsNPIds)
				end
			catch
				Class2:Reason2 ->
					{error, {Class2, Reason2}}
			end
	end.

harvest_pair({FromLayer, ToLayer, FromCoord, ToCoord}, CPP_PIds, CEP_PIds) ->
	substrate:static_fanout(CPP_PIds, FromCoord, ToCoord),
	Weight = substrate:fanin(CEP_PIds, void),
	#{layers => {FromLayer, ToLayer}, from => FromCoord, to => ToCoord, weight => Weight}.

lookup_pid(IdsNPIds, Id) ->
	case catch ets:lookup_element(IdsNPIds, Id, 2) of
		{'EXIT', _} -> undefined;
		PId -> PId
	end.

terminate_units([Pid | Rest]) when is_pid(Pid) ->
	Pid ! {self(), terminate},
	terminate_units(Rest);
terminate_units([_ | Rest]) ->
	terminate_units(Rest);
terminate_units([]) ->
	ok.

spawn_cerebral_units(IdsNPIds, _Type, []) ->
	ets:insert(IdsNPIds, {bias, bias}),
	ok;
spawn_cerebral_units(IdsNPIds, Type, [Id | Rest]) ->
	PId = Type:gen(self(), node()),
	ets:insert(IdsNPIds, {Id, PId}),
	ets:insert(IdsNPIds, {PId, Id}),
	spawn_cerebral_units(IdsNPIds, Type, Rest).

link_substrate_cpp(CPP_Ids, IdsNPIds, Substrate_PId) ->
	[begin
		CPP = genotype:dirty_read({sensor, CPP_Id}),
		CPP_PId = ets:lookup_element(IdsNPIds, CPP_Id, 2),
		Cx_PId = lookup_pid(IdsNPIds, CPP#sensor.cx_id),
		Fanout_PIds = [lookup_pid(IdsNPIds, Id) || Id <- CPP#sensor.fanout_ids],
		CPP_PId ! {self(), {CPP_Id, Cx_PId, Substrate_PId, CPP#sensor.name, CPP#sensor.vl, CPP#sensor.parameters, Fanout_PIds}}
	end || CPP_Id <- CPP_Ids],
	ok.

link_substrate_cep(CEP_Ids, IdsNPIds, Substrate_PId) ->
	[begin
		CEP = genotype:dirty_read({actuator, CEP_Id}),
		CEP_PId = ets:lookup_element(IdsNPIds, CEP_Id, 2),
		Cx_PId = lookup_pid(IdsNPIds, CEP#actuator.cx_id),
		Fanin_PIds = [lookup_pid(IdsNPIds, Id) || Id <- CEP#actuator.fanin_ids],
		CEP_PId ! {self(), {CEP_Id, Cx_PId, Substrate_PId, CEP#actuator.name, CEP#actuator.parameters, Fanin_PIds}}
	end || CEP_Id <- CEP_Ids],
	ok.

link_neurons([NId | Rest], IdsNPIds, HeredityType) ->
	N = genotype:dirty_read({neuron, NId}),
	NPId = ets:lookup_element(IdsNPIds, NId, 2),
	Cx_PId = lookup_pid(IdsNPIds, N#neuron.cx_id),
	SI_PIdPs = convert_idps2pidps(IdsNPIds, N#neuron.input_idps, []),
	MI_PIdPs = convert_idps2pidps(IdsNPIds, N#neuron.input_idps_modulation, []),
	O_PIds = [lookup_pid(IdsNPIds, Id) || Id <- N#neuron.output_ids],
	RO_PIds = [lookup_pid(IdsNPIds, Id) || Id <- N#neuron.ro_ids],
	NPId ! {self(), {NId, Cx_PId, N#neuron.af, N#neuron.pf, N#neuron.aggr_f, HeredityType, SI_PIdPs, MI_PIdPs, O_PIds, RO_PIds}},
	link_neurons(Rest, IdsNPIds, HeredityType);
link_neurons([], _IdsNPIds, _HeredityType) ->
	ok.

convert_idps2pidps(IdsNPIds, [{Id, Weights} | Rest], Acc) ->
	convert_idps2pidps(IdsNPIds, Rest, [{lookup_pid(IdsNPIds, Id), Weights} | Acc]);
convert_idps2pidps(_IdsNPIds, [], Acc) ->
	lists:reverse(Acc).

