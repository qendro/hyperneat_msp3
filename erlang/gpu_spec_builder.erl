-module(gpu_spec_builder).
-compile(export_all).
-export([
    build_scape_data/0,
    build_agent_spec/1
]).

%% GPU SPEC BUILDING MODULE
%% Builds agent specs for GPU evaluation (used by exoself async spec building)

-include("records.hrl").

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

%%%===================================================================
%%% Spec Builder Helper Functions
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
			
			%% Use weight matrices (optimal for GPU) and extract layer sizes only
			try
				WeightMatrices = harvest_weight_matrices(SubstrateLayers, Agent, CPP_Ids, CEP_Ids, NIds),
				LayerSizes = extract_layer_sizes(SubstrateLayers),
				#{status => ready,
				  weight_matrices => WeightMatrices,
				  layer_sizes => LayerSizes,
				  linkform => l2l_feedforward}
			catch
				error:Reason:Stacktrace ->
					fx:log(io_lib:format("GPU_SPEC harvest failed: ~p~nStacktrace: ~p~n", [Reason, Stacktrace])),
					#{status => harvest_failed, reason => Reason, linkform => LinkForm}
			end;
		_ ->
			#{status => unsupported_linkform, linkform => LinkForm}
	end.

%% @private Extract layer sizes from substrate layers (just neurode counts, no coordinates)
%% Returns simple list: [size_layer0, size_layer1, ..., size_layerN]
extract_layer_sizes(SubstrateLayers) ->
	[length(Layer) || Layer <- SubstrateLayers].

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

%% @doc Harvest weights organized by layer transitions (not individual pairs)
%% Returns list of weight matrices, one per layer transition.
%% Uses row-major ordering (FromCoord outer loop, ToCoord inner loop).
%% Python side reshapes as [from_dim, to_dim] then transposes to [to_dim, from_dim].
harvest_weight_matrices([_SingleLayer], _Agent, _CPP_Ids, _CEP_Ids, _NIds) ->
	[];
harvest_weight_matrices(Layers, Agent, CPP_Ids, CEP_Ids, NIds) ->
	%% Spawn processes once for all layers (more efficient than per-pair spawning)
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
		
		%% Harvest weights layer by layer
		Matrices = harvest_weight_matrices_loop(Layers, 0, CPP_PIds, CEP_PIds, []),
		
		%% Cleanup
		terminate_units(CPP_PIds),
		terminate_units(CEP_PIds),
		terminate_units([lookup_pid(IdsNPIds, Id) || Id <- NIds]),
		
		Matrices
	catch
		Class:Reason:Stacktrace ->
			%% Cleanup on error
			catch terminate_units([lookup_pid(IdsNPIds, Id) || Id <- CPP_Ids]),
			catch terminate_units([lookup_pid(IdsNPIds, Id) || Id <- CEP_Ids]),
			catch terminate_units([lookup_pid(IdsNPIds, Id) || Id <- NIds]),
			erlang:raise(Class, {harvest_matrices_failed, Reason}, Stacktrace)
	after
		catch ets:delete(IdsNPIds)
	end.

%% @private Loop through layers and harvest weight matrices
harvest_weight_matrices_loop([PrevLayer, CurrLayer | Rest], LayerIdx, CPP_PIds, CEP_PIds, Acc) ->
	FromCoords = [Coord || {Coord, _, _} <- PrevLayer],
	ToCoords = [Coord || {Coord, _, _} <- CurrLayer],
	
	%% Harvest weights for all pairs in this layer transition
	%% Order: row-major (FromCoord outer, ToCoord inner)
	Weights = harvest_layer_weights(FromCoords, ToCoords, CPP_PIds, CEP_PIds),
	
	%% Validate weight count
	ExpectedCount = length(FromCoords) * length(ToCoords),
	ActualCount = length(Weights),
	case ActualCount of
		ExpectedCount -> 
			ok;
		_ -> 
			error({weight_count_mismatch, 
				   #{layer_idx => LayerIdx,
					 expected => ExpectedCount,
					 actual => ActualCount,
					 from_dim => length(FromCoords),
					 to_dim => length(ToCoords)}})
	end,
	
	Matrix = #{
		from_layer => LayerIdx,
		to_layer => LayerIdx + 1,
		from_dim => length(FromCoords),
		to_dim => length(ToCoords),
		weights => Weights  % Flat list in row-major order (FromCoord outer, ToCoord inner)
	},
	
	harvest_weight_matrices_loop([CurrLayer | Rest], LayerIdx + 1, CPP_PIds, CEP_PIds, [Matrix | Acc]);
harvest_weight_matrices_loop([_LastLayer], _LayerIdx, _CPP_PIds, _CEP_PIds, Acc) ->
	lists:reverse(Acc).

%% @doc Harvest all weights for a layer transition in ROW-MAJOR order
%% List comprehension iterates: FromCoord (outer), ToCoord (inner)
%% Order: (from0,to0), (from0,to1), ..., (from1,to0), (from1,to1), ...
%% Python reshapes as [from_dim, to_dim] then transposes to [to_dim, from_dim]
harvest_layer_weights(FromCoords, ToCoords, CPP_PIds, CEP_PIds) ->
	[begin
		substrate:static_fanout(CPP_PIds, FromCoord, ToCoord),
		substrate:fanin(CEP_PIds, void)
	 end || FromCoord <- FromCoords, ToCoord <- ToCoords].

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






