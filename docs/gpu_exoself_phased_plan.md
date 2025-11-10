## GPU ExoSelf Migration Plan

### Guiding Principles
- Preserve the legacy implementation under `exoself_old.erl`; rebuild the GPU-ready workflow in a fresh `exoself.erl` so we can iterate without destabilising live agents.
- Restrict the GPU pipeline to substrate feedforward phenotypes in this first wave.
- Erlang continues to own the NEAT control plane (CPP/CEP neurons, genotype database, mutation pipeline, population manager).
- Any one-off scaffolding, scripts, or throwaway tests must sit in modules/files prefixed with `delete_` so we can purge them easily once a phase is complete.
- Shift from per-connection polling to full weight harvest: we still instantiate CPP/CEP/NEAT processes in Erlang, but instead of the substrate asking for weights on demand, we enumerate every substrate connection once, compute its weight via the NEAT pipeline, package the entire weight tensor (plus metadata) into the GPU spec, and run the timestep loop exclusively on the GPU.

---

### Phase 0 – Cortex Bypass ✅ (completed)
- Leave legacy `exoself.erl` in place; inject temporary helper to log phenotype info and send fake `{evaluation_completed, …}` message.
- No GPU integration yet—just validates that exoself can terminate without the cortex runtime.

Status: ✅ (fake-completion path running, logs captured in `fx_log.log`).

---

### Phase 1 – GPU Spec Prototype ✅ (completed)
**Objective:** Build a minimal agent bootstrap that gathers everything the GPU needs and logs/transmits a spec, but still short-circuits evaluation.

1. **Module scaffolding**
   - Create the new `exoself.erl` exporting `start/3` (and helpers mirroring legacy signatures).
   - Internally, call a dedicated `prep_gpu/3` that replaces the historical `prep/3`.

2. **Genotype-driven data collection**
   - Pull agent, cortex, substrate, sensor, actuator records via `genotype:dirty_read`.
   - Construct `gpu_spec_v1` (map or record) containing:
     - Agent metadata: `agent_id`, `generation`, `specie_id`, `encoding`, `opmode`.
     - RNG seed (record the pre-seed timestamp and reuse for random module).
     - Substrate slice: `densities`, `plasticity`, `linkform`, `cpp_ids`, `cep_ids`.
     - Sensor list: `[{sid, name, vl, parameters, scape}]`.
     - Actuator list: `[{aid, name, vl, parameters, fanin_ids, scape}]`.
     - ID maps: raw lists of sensor/neuron/actuator/cpp/cep identifiers (no PIDs).
   - Spawn CPP/CEP/NEAT processes long enough to evaluate weights, but do not build the substrate runtime; the entire interaction happens inside the new module.
   - Enumerate every substrate connection (based on `densities` + `linkform`), run each presynaptic/postsynaptic coordinate through the CPP → NEAT → CEP pipeline, and store the resulting `{FromCoord, ToCoord, Weight}` tuples in the spec (or at least as counts for Phase 1 logging).

3. **Logging / Stub response**
   - `fx:log("GPU_SPEC_V1: ~p", [Spec])`.
   - Immediately send self (or caller) a canned `{evaluation_completed, FakeFitness, FakeCycles, FakeTime, true}` tuple so the population monitor keeps flowing.

4. **Acceptance**
   - Launch `exoself_gpu:start/3` for a substrate agent in gt mode.
   - Confirm a single `GPU_SPEC_V1` log with all sections populated.
   - Confirm termination message reaches population monitor with fake metrics.

_All temporary experimentation helpers for this phase (if needed) live in modules starting with `delete_`, e.g., `delete_gpu_spec_printer.erl`._

---

### Phase 2 – Full Phenotype Snapshot ✅ (completed)
**Objective:** Extend the spec to include everything the GPU will need to rebuild runtime state, still without the GPU handshake.

1. **Augment `gpu_spec_v1` → `gpu_spec_v2`**
   - Add `neurons_meta`: per neuron `{nid, af, pf, aggr_f, input_ids, output_ids, ro_ids}` from genotype.
   - Add `weights`: call `genotype:dirty_read` + `weight_store` or reuse existing backup logic to fetch static synaptic weights (include both signal and modulation tuples).
   - Replace the Phase-1 connection count placeholder with the full connection tensor captured during the CPP→NEAT→CEP sweep so the GPU receives explicit `{FromCoord, ToCoord, Weight}` rows (plus modulation data when present).
   - Add tuning knobs: `max_attempts`, `tuning_selection_f`, `tuning_duration_f`, `annealing_parameter`, `perturbation_range`.
   - Include optional metadata: `spec_version = "v2"`, `fitness_aggregation = erlang`.

2. **Reseeding determinism**
   - Capture the current random seed tuple and store inside the spec so the GPU can reproduce NEAT-side stochastic choices if necessary.

3. **Acceptance**
   - Re-run; validate `GPU_SPEC_V2` log includes neuron meta and weights arrays.
   - Sizes must align with genotype counts (sanity checks in log output).

_Any temporary code used solely for validation (e.g., comparing counts) goes into `delete_*` modules/scripts._

---

### Phase 3 – GPU Handshake Skeleton (next)
**Objective:** Verify end-to-end messaging without real GPU compute—port-based RPC to a stub Python service.

1. **Port wrapper**
   - Implement `exo_gpu_port.erl` (keep production-ready, not prefixed with `delete_`):
     - `start/0` opens port to `python gpu_engine_stub.py`.
     - Use term_to_binary framing (`<<Len:32/integer, Payload/binary>>`).
     - Functions: `send_spec(Port, Spec)`, `await_eval(Port)`, `stop(Port)`.

2. **Integrate in new `exoself`**
   - After constructing `gpu_spec_v2` (with the full connection tensor), start the port, send the spec, and wait for `{evaluation_completed, F, C, T, Goal}`.
   - On response, forward the tuple to the existing loop/termination logic (still with no NEAT weight perturbations yet).
   - Skip spawning sensors/neurons/actuators/substrate entirely while in GPU mode.

3. **Python stub**
   - `gpu_engine_stub.py` (lives under `python/` or `priv/`):
     - Parses incoming term, logs receipt, immediately sends back canned evaluation tuple.
     - Marked as production placeholder—no `delete_` prefix since we’ll evolve it.

4. **Acceptance**
   - Observe `GPU_SPEC_V2` log.
   - Ensure exoself waits on port and terminates only after stub replies.
   - No other Erlang modules altered.

---

### Phase 4 – GPU Execution & Weight Operations (upcoming)
**Objective:** Run real rollouts on the GPU and keep Erlang’s memetic tuning intact.

1. **Spec Enhancements**
   - Add explicit neuron ordering/index map so GPU can respond to perturbation/backup by id.
   - Include scape wiring information (instruments, initial account state, dataset offsets) so Python can instantiate the environment without Erlang assistance.
   - Switch `fitness_aggregation` to `"gpu"` when the GPU is authoritative.

2. **Message proxying**
   - In `exoself_gpu:loop/2 (gt)`:
     - Forward `weight_perturb`, `weight_backup`, `weight_restore`, `get_backup` messages to the GPU port instead of Erlang neuron PIDs.
     - GPU must maintain mutable weight state, respond synchronously with `{ok, …}` and the same payload shapes (`{NId, SWeightTuples, MWeightTuples}`).

3. **Backup pipeline**
   - On termination, request backup from GPU, then reuse existing `backup_genotype/2` to write weights back into Mnesia (unchanged schema).

4. **Acceptance**
   - Fitness varies per attempt, demonstrating real rollouts.
   - Weight backup/restore honours memetic improvement logic.
   - Genotype backups reflect GPU-returned weights.

5. **Testing utilities**
   - Any ad-hoc tooling (e.g., replay scripts, miniature GPU fakers) lives in `delete_*` modules and is removed after validation.

---

### Phase 5 (Future) – Extended Features
- Support additional substrate topologies (recurrent, modulatory).
- Introduce batched evaluation (multiple agents per GPU call).
- Add telemetry channel for detailed diagnostics (per-sensor traces, weight heatmaps).
- Consider port supervision/restarting for robustness.

---

### Migration Checklist
- [x] Create new `exoself.erl` skeleton mirroring `start/3`.
- [x] Implement Phase 1 spec logging and fake evaluation.
- [x] Expand spec for Phase 2 (neuron metadata, full connection weights).
- [ ] Build `exo_gpu_port.erl` and Python stub for Phase 3 handshake.
- [ ] Wire weight-perturbation proxying and real GPU compute (Phase 4).
- [ ] Gradually retire legacy cortex/substrate spawning when GPU path stabilises.
- [ ] Remove any `delete_*` helpers once each phase is signed off.

---

### Notes
- Maintain separate configuration toggle (e.g., `config:use_gpu_exoself/0`) to switch between legacy and GPU paths, giving us a quick rollback.
- For reproducibility, log versioned specs and GPU responses with timestamps.
- Document the spec schema alongside this plan to keep Erlang ↔ Python contract stable.

