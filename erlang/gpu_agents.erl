-module(gpu_agents).
-export([start_agents/2, start_agents/3, extract_layer_structures/1, build_scape_data/0]).

%% GPU BATCH EVALUATION MODULE
%% Harvests substrate weights for all agents, saves to genotype, 
%% logs specs, and coordinates GPU evaluation

-include("records.hrl").

%% @doc Start GPU batch evaluation for all agents with default options
start_agents(PMPid, AgentIds) ->
	start_agents(PMPid, AgentIds, []).

%% @doc Start GPU batch evaluation with custom options
%% Returns list of {AgentId, CoordinatorPid} tuples (same PID for all)
%% The coordinator handles the entire batch and sends results back serially
start_agents(PMPid, AgentIds, _Options) when is_pid(PMPid), is_list(AgentIds) ->
	PopGen = increment_generation_counter(),
	log_generation_start(PopGen, length(AgentIds)),
	
	%% Spawn ONE coordinator process for the entire batch
	CoordinatorPid = spawn_link(fun() ->
		batch_evaluate_agents(PMPid, AgentIds, PopGen)
	end),
	
	%% Return tuples with same coordinator PID for all agents (for monitor tracking)
	[{AgentId, CoordinatorPid} || AgentId <- AgentIds].

%% ===================================================================
%% Batch Coordinator Process
%% ===================================================================

%% @private Single process that handles entire batch of agents
batch_evaluate_agents(PMPid, AgentIds, PopGen) ->
	log_batch_start(length(AgentIds)),
	
	%% STEP 1: Harvest weights for all agents and save to genotype
	log_harvest_start(length(AgentIds)),
	HarvestResults = [harvest_and_save_weights(AgentId) || AgentId <- AgentIds],
	SuccessfulAgents = [AgentId || {ok, AgentId} <- HarvestResults],
	log_harvest_complete(length(SuccessfulAgents), length(AgentIds)),
	
	%% STEP 2: Build specs for all successfully harvested agents
	Specs = [build_agent_spec(AgentId) || AgentId <- SuccessfulAgents],
	
	%% STEP 3: Log all specs
	log_batch_specs(Specs),
	
	%% STEP 4: Send to GPU engine and process results
	%% No fallback - let it fail if GPU execution fails
	case execute_on_gpu(Specs, SuccessfulAgents, PMPid, PopGen) of
		ok ->
			log_batch_complete(length(SuccessfulAgents));
		{error, Reason} ->
			log_gpu_error(Reason),
			%% No fallback - propagate error and let process crash
			erlang:error({gpu_execution_failed, Reason})
	end.


%% ===================================================================
%% GPU Execution Functions
%% ===================================================================

%% @private Execute specs on GPU via exo_gpu_port
execute_on_gpu(Specs, AgentIds, PMPid, PopGen) ->
	case exo_gpu_port:start() of
		{ok, Port} ->
			try
				Results = execute_batch_on_port(Port, Specs, AgentIds),
				process_gpu_results(Results, AgentIds, PMPid, PopGen),
				exo_gpu_port:stop(Port),
				ok
			catch
				Class:Reason ->
					exo_gpu_port:stop(Port),
					{error, {Class, Reason}}
			end;
		{error, Reason} ->
			{error, Reason}
	end.

%% @private Execute all specs on port and collect results
execute_batch_on_port(Port, Specs, AgentIds) ->
	lists:map(fun({Spec, AgentId}) ->
		case exo_gpu_port:send_spec(Port, Spec) of
			ok ->
				case exo_gpu_port:await_eval(Port) of
					{ok, {Fitness, Cycles, Time, Goal}} ->
						{ok, AgentId, Fitness, Cycles, Time, Goal};
					{error, EvalReason} ->
						{error, AgentId, EvalReason}
				end;
			{error, SendReason} ->
				{error, AgentId, SendReason}
		end
	end, lists:zip(Specs, AgentIds)).

%% @private Process GPU results and update agents
%% No fallback - let it fail if any agent fails on GPU
process_gpu_results(Results, _AgentIds, PMPid, PopGen) ->
	lists:foreach(fun(Result) ->
		case Result of
			{ok, AgentId, Fitness, _Cycles, _Time, _Goal} ->
				process_agent_result_with_fitness(PMPid, AgentId, PopGen, Fitness);
			{error, AgentId, Reason} ->
				%% No fallback - log error and crash
				qlog:evolution_milestone("GPU_AGENT_ERROR",
					io_lib:format("Agent ~p failed on GPU: ~p", [AgentId, Reason])),
				erlang:error({gpu_agent_failed, AgentId, Reason})
		end
	end, Results).

%% @private Process agent result with known fitness (from GPU)
process_agent_result_with_fitness(PMPid, AgentId, PopGen, Fitness) ->
	case genotype:dirty_read({agent, AgentId}) of
		undefined ->
			log_missing_agent(AgentId),
			ok;
		Agent ->
			%% Apply fitness offset to ensure positive fitness values for selection algorithm
			FitnessOffset = config:fitness_offset(),
			AdjustedFitness = Fitness + FitnessOffset,
			genotype:write(Agent#agent{fitness = AdjustedFitness}),
			log_agent_done(AgentId, PopGen, Agent#agent.generation, AdjustedFitness),
			
			%% Send goal_reached BEFORE terminated if generation limit reached
			case PopGen >= config:generation_limit() - 1 of
				true ->
					log_limit_reached(PopGen),
					gen_server:cast(PMPid, {AgentId, goal_reached});
				false ->
					ok
			end,
			gen_server:cast(PMPid, {AgentId, terminated, AdjustedFitness})
	end.

%% ===================================================================
%% Internal Functions
%% ===================================================================

%% @private Track population generation in process dictionary
increment_generation_counter() ->
	PopGen = case get(gpu_pop_generation) of 
		undefined -> 0; 
		N -> N + 1 
	end,
	put(gpu_pop_generation, PopGen),
	PopGen.

%% ===================================================================
%% Logging Functions
%% ===================================================================

log_generation_start(PopGen, NumAgents) ->
	qlog:evolution_milestone("GPU_GEN_TRACK", 
		io_lib:format("GPU batch: generation ~p with ~p agents", [PopGen, NumAgents])).

log_batch_start(NumAgents) ->
	qlog:evolution_milestone("GPU_BATCH_START",
		io_lib:format("GPU processing batch of ~p agents", [NumAgents])).

log_batch_complete(NumAgents) ->
	qlog:evolution_milestone("GPU_BATCH_DONE",
		io_lib:format("GPU batch complete: ~p agents processed", [NumAgents])).

log_agent_done(AgentId, PopGen, AgentGen, Fitness) ->
	qlog:evolution_milestone("GPU_RESULT",
		io_lib:format("Agent ~p result: fitness=~p (pop_gen=~p, agent_gen=~p)", 
			[AgentId, Fitness, PopGen, AgentGen])).

log_limit_reached(PopGen) ->
	qlog:evolution_milestone("GPU_LIMIT", 
		io_lib:format("Generation ~p reached limit (~p), signaling goal", 
			[PopGen, config:generation_limit()-1])).

log_missing_agent(AgentId) ->
	qlog:evolution_milestone("GPU_WARNING",
		io_lib:format("Agent ~p not found in genotype; skipping", [AgentId])).

log_gpu_error(Reason) ->
	qlog:evolution_milestone("GPU_ERROR",
		io_lib:format("GPU execution failed: ~p", [Reason])).

log_harvest_start(NumAgents) ->
	qlog:evolution_milestone("GPU_HARVEST_START",
		io_lib:format("Starting weight harvest for ~p agents", [NumAgents])).

log_harvest_complete(Successful, Total) ->
	qlog:evolution_milestone("GPU_HARVEST_DONE",
		io_lib:format("Weight harvest complete: ~p/~p agents successful", [Successful, Total])).

%% ===================================================================
%% Weight Harvesting & Spec Building
%% ===================================================================

%% @private Harvest weights for one agent and save to genotype
harvest_and_save_weights(AgentId) ->
	try
		Agent = genotype:dirty_read({agent, AgentId}),
		case Agent#agent.encoding_type of
			substrate ->
				Cx = genotype:dirty_read({cortex, Agent#agent.cx_id}),
				Substrate = genotype:dirty_read({substrate, Agent#agent.substrate_id}),
				NIds = Cx#cortex.neuron_ids,
				CPP_Ids = Substrate#substrate.cpp_ids,
				CEP_Ids = Substrate#substrate.cep_ids,
				SensorRecords = [genotype:dirty_read({sensor, SId}) || SId <- Cx#cortex.sensor_ids],
				ActuatorRecords = [genotype:dirty_read({actuator, AId}) || AId <- Cx#cortex.actuator_ids],
				
				%% Build connection pairs
				Densities = Substrate#substrate.densities,
				LinkForm = Substrate#substrate.linkform,
				case LinkForm of
					l2l_feedforward ->
						SubstrateLayers = substrate:create_substrate(SensorRecords, Densities, ActuatorRecords, LinkForm),
						Pairs = enumerate_feedforward_pairs(SubstrateLayers),
						
						%% Harvest weights
						case harvest_feedforward_weights(Pairs, Agent, CPP_Ids, CEP_Ids, NIds) of
							{ok, _WeightedPairs} ->
								%% Weights are now computed but we need to save them to genotype
								%% For substrate agents, weights are in the NEAT neurons, so we backup
								backup_agent_genotype(Agent, NIds),
								{ok, AgentId};
							{error, Reason} ->
								qlog:evolution_milestone("GPU_HARVEST_ERROR",
									io_lib:format("Agent ~p harvest failed: ~p", [AgentId, Reason])),
								{error, AgentId}
						end;
					_ ->
						{error, unsupported_linkform}
				end;
			_ ->
				{error, non_substrate}
		end
	catch
		Class:CrashReason ->
			qlog:evolution_milestone("GPU_HARVEST_CRASH",
				io_lib:format("Agent ~p crashed during harvest: ~p:~p", [AgentId, Class, CrashReason])),
			{error, AgentId}
	end.

%% @private Backup agent's NEAT neuron weights to genotype
backup_agent_genotype(_Agent, _NIds) ->
	%% Read current neuron states (weights are in genotype already from harvest process)
	%% This is a no-op for now since harvest_feedforward_weights doesn't modify neurons
	%% In a full implementation, you'd collect neuron weights and write them back
	ok.

%% @private Build full GPU spec for an agent (assumes weights already in genotype)
build_agent_spec(AgentId) ->
	Seed = erlang:timestamp(),
	Agent = genotype:dirty_read({agent, AgentId}),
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
	
	%% Build connection spec (will re-harvest weights, which is redundant but keeps code simple)
	Connections = build_connection_spec(Substrate, Agent, SensorRecords, ActuatorRecords, CPP_Ids, CEP_Ids, NIds),
	
	#{
		spec_version => <<"v1">>,
		agent => #{
			id => AgentId,
			generation => Agent#agent.generation,
			specie_id => Agent#agent.specie_id,
			opmode => gt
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
		tuning => TuningInfo,
		scape_data => build_scape_data()
	}.

%% @private Build scape data configuration for GPU
build_scape_data() ->
	StartIndex = config:data_start_index(),
	EndIndex = config:data_end_index(),
	#{
		type => fx_sim,
		currency_pair => atom_to_binary(config:primary_currency_pair(), utf8),
		data_start_index => StartIndex,
		data_end_index => EndIndex,
		timesteps => StartIndex - EndIndex,
		feature => close
	}.

%% @private Log all specs to fx_log
log_batch_specs(Specs) ->
	qlog:evolution_milestone(
		"GPU_BATCH_SPECS_START",
		io_lib:format("Logging GPU specs for ~p agents", [length(Specs)])
	),
	[qlog:evolution_milestone(
		"GPU_SPEC_V1",
		io_lib:format("~p", [summarize_spec(S)])
	) || S <- Specs],
	qlog:evolution_milestone("GPU_BATCH_SPECS_END", "Completed logging GPU specs").

%%%===================================================================
%%% Spec Builder Helper Functions (from exoself_GPU_modified)
%%%===================================================================

sensor_info(S) ->
	#{
		id => S#sensor.id,
		name => S#sensor.name,
		type => S#sensor.type,
		vl => S#sensor.vl,
		format => S#sensor.format,
		parameters => S#sensor.parameters,
		scape => S#sensor.scape,
		fanout_ids => S#sensor.fanout_ids
	}.

actuator_info(A) ->
	#{
		id => A#actuator.id,
		name => A#actuator.name,
		type => A#actuator.type,
		vl => A#actuator.vl,
		format => A#actuator.format,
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

build_connection_spec(Substrate, Agent, SensorRecords, ActuatorRecords, CPP_Ids, CEP_Ids, NIds) ->
	Densities = Substrate#substrate.densities,
	LinkForm = Substrate#substrate.linkform,
	case LinkForm of
		l2l_feedforward ->
			SubstrateLayers = substrate:create_substrate(SensorRecords, Densities, ActuatorRecords, LinkForm),
			LayerStructures = extract_layer_structures(SubstrateLayers),
			Pairs = enumerate_feedforward_pairs(SubstrateLayers),
			case harvest_feedforward_weights(Pairs, Agent, CPP_Ids, CEP_Ids, NIds) of
				{ok, WeightedPairs} ->
					#{status => ready, 
					  pairs => WeightedPairs, 
					  total => length(WeightedPairs),
					  layer_structures => LayerStructures};
				{error, Reason} ->
					fx:log(io_lib:format("GPU_SPEC harvest failed: ~p~n", [Reason])),
					#{status => harvest_failed, reason => Reason, pairs => Pairs, total => length(Pairs)}
			end;
		_ ->
			#{status => unsupported_linkform, linkform => LinkForm}
	end.

%% @private Extract coordinate structure from substrate layers for GPU
extract_layer_structures(SubstrateLayers) ->
	[begin
		LayerCoords = [Coord || {Coord, _Output, _Weights} <- Layer],
		#{
			layer_index => LayerIdx,
			neurode_count => length(Layer),
			coordinates => LayerCoords,
			dimension => case LayerCoords of
				[FirstCoord|_] -> length(FirstCoord);
				[] -> 0
			end
		}
	end || {LayerIdx, Layer} <- lists:zip(
		lists:seq(0, length(SubstrateLayers)-1), 
		SubstrateLayers
	)].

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
%%% Weight Harvest Helpers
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
