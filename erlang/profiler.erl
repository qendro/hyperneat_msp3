-module(profiler).
-compile(export_all).

%% Simple profiling utilities for HyperNEAT system

%% Quick fprof profile - writes to /tmp
quick_fprof() ->
    quick_fprof("/tmp/quick_fprof.trace", "/tmp/quick_fprof.analysis").

quick_fprof(TraceFile, AnalysisFile) ->
    io:format("Starting fprof trace to ~s~n", [TraceFile]),
    fprof:trace([start, {file, TraceFile}]),
    io:format("Tracing started. Run your benchmark now.~n"),
    io:format("When done, call: profiler:stop_and_analyze(~p, ~p)~n", [TraceFile, AnalysisFile]),
    ok.

%% Stop tracing and analyze
stop_and_analyze(TraceFile, AnalysisFile) ->
    io:format("Stopping trace...~n"),
    fprof:trace(stop),
    io:format("Processing trace (this may take a while)...~n"),
    fprof:profile({file, TraceFile}),
    io:format("Generating analysis...~n"),
    fprof:analyse([totals, {dest, AnalysisFile}, {cols, 200}, {sort, acc}]),
    io:format("Analysis saved to ~s~n", [AnalysisFile]),
    ok.

%% Profile for specific duration
profile_duration(Seconds, TraceFile, AnalysisFile) ->
    io:format("Starting ~p second fprof trace~n", [Seconds]),
    fprof:trace([start, {file, TraceFile}]),
    timer:sleep(Seconds * 1000),
    stop_and_analyze(TraceFile, AnalysisFile).

%% eprof profiling (lighter weight)
eprof_start() ->
    eprof:start(),
    eprof:start_profiling([processes]),
    io:format("eprof profiling started~n"),
    ok.

eprof_stop() ->
    eprof:stop_profiling(),
    eprof:analyze(total),
    eprof:log("/tmp/eprof_results"),
    eprof:stop(),
    io:format("eprof results saved to /tmp/eprof_results~n"),
    ok.

eprof_profile(Seconds) ->
    eprof_start(),
    io:format("Profiling for ~p seconds...~n", [Seconds]),
    timer:sleep(Seconds * 1000),
    eprof_stop(),
    ok.

%% Memory-efficient selective module profiling using dbg
%% Only traces your core HyperNEAT modules
selective_start() ->
    dbg:tracer(),
    dbg:p(all, [c, timestamp]),
    Modules = [
        neuron,
        substrate,
        substrate_cpp,
        substrate_cep,
        cortex,
        exoself,
        genotype,
        signal_aggregator,
        benchmarker,
        population_monitor,
        sensor,
        actuator
    ],
    [dbg:tpl(M, []) || M <- Modules],
    io:format("Selective tracing started for modules: ~p~n", [Modules]),
    io:format("Trace output goes to console. For file output, use selective_start_file/1~n"),
    ok.

%% Selective tracing to file (uses dbg with file output)
selective_start_file(LogFile) ->
    dbg:tracer(file, {LogFile, wrap, "10M"}),
    dbg:p(all, [c, timestamp]),
    Modules = [
        neuron,
        substrate,
        substrate_cpp,
        substrate_cep,
        cortex,
        exoself,
        genotype,
        signal_aggregator,
        benchmarker,
        population_monitor,
        sensor,
        actuator
    ],
    [dbg:tpl(M, []) || M <- Modules],
    io:format("Selective tracing to file ~s started for modules: ~p~n", [LogFile, Modules]),
    ok.

%% Stop selective tracing
selective_stop() ->
    dbg:stop(),
    io:format("Selective tracing stopped~n"),
    ok.

%% Eprof with automatic benchmark start/stop
eprof_with_benchmark(BenchmarkId, DurationSeconds) ->
    io:format("Starting eprof profiling for ~p seconds~n", [DurationSeconds]),
    eprof:start(),
    eprof:start_profiling([processes]),
    io:format("Starting benchmark: ~p~n", [BenchmarkId]),
    benchmarker:start(BenchmarkId),
    io:format("Waiting ~p seconds...~n", [DurationSeconds]),
    timer:sleep(DurationSeconds * 1000),
    io:format("Stopping benchmark and profiling...~n"),
    eprof:stop_profiling(),
    io:format("Analyzing results...~n"),
    eprof:analyze(total),
    AnalysisFile = io_lib:format("/tmp/eprof_~p_~ps.txt", [BenchmarkId, DurationSeconds]),
    eprof:log(AnalysisFile),
    eprof:stop(),
    io:format("Results saved to ~s~n", [AnalysisFile]),
    {ok, AnalysisFile}. 