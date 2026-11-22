# Fast Path Verification Approach

## Overview
This document outlines the verification approach to confirm that the fast path implementation produces identical sense/act outputs compared to the current implementation.

## Key Invariants to Verify

### 1. Sensor Outputs (Sense Phase)
- **PLI sensors**: L2-normalized sliding windows must match exactly
- **PCI sensors**: Heatmap outputs must match exactly (same binning, normalization)
- **Internal sensors**: Position, entry_price, prev_pc must match exactly

### 2. Forward Pass Outputs
- Action values (after tanh) must match exactly for identical inputs
- Weight matrix operations must produce identical results

### 3. Scape State Updates (Act Phase)
- Position changes (open/close/reverse) must match exactly
- Balance, realized_pnl, unrealized_pnl must match exactly
- Goal flags must match exactly (same halt conditions)

### 4. Final Fitness
- Fitness = balance + unrealized_pnl must match exactly
- Goal flags must match exactly

## Verification Strategy

### Phase 1: Unit Tests (Isolated Components)

1. **SensorBank Cache Verification**
   - Compare PLI cache outputs vs. current `FlexiblePLISensor.sense()` for each timestep
   - Compare PCI cache outputs vs. current `FlexiblePCISensor.sense()` for each timestep
   - Use same price data, same parameters
   - Assert: `torch.allclose(cache_output, current_output, rtol=1e-5, atol=1e-6)`

2. **BatchedForward Verification**
   - Compare scripted forward vs. current `_forward_timestep()` 
   - Use same weights, same inputs
   - Assert: `torch.allclose(scripted_output, current_output, rtol=1e-5, atol=1e-6)`

3. **Fused Scape Step Verification**
   - Compare `_fused_step()` vs. current `_update_trading_state()` + helper methods
   - Use same actions, same price, same initial state
   - Assert: All state tensors match exactly (position, entry_price, balance, etc.)

### Phase 2: Integration Tests (Full Episode)

1. **Single Agent Episode**
   - Run current implementation: record all intermediate outputs (obs, actions, state) at each timestep
   - Run fast path implementation: record all intermediate outputs
   - Compare timestep-by-timestep:
     - Observation buffers (all sensors)
     - Action buffers
     - Scape state (position, entry_price, balance, realized_pnl, prev_pc)
   - Assert: All match exactly (within floating point tolerance)

2. **Batch Episode**
   - Run batch of 8 agents with current implementation
   - Run same batch with fast path
   - Compare per-agent results:
     - Final fitness
     - Goal flags
     - Final state (position, balance, etc.)

### Phase 3: Regression Tests (Real Specs)

1. **Load Real Agent Specs**
   - Use actual specs from Erlang (via spec_cache)
   - Run both implementations side-by-side
   - Compare final fitness and goal flags

2. **Edge Cases**
   - Very short episodes (t < window_size)
   - Agents that hit balance halt early
   - Agents that never open positions
   - Agents that reverse positions multiple times

## Implementation Notes

### Floating Point Tolerance
- Use `torch.allclose()` with `rtol=1e-5, atol=1e-6` for most comparisons
- For exact integer comparisons (position, units): use `torch.equal()`
- For boolean comparisons (goal_flags): use `torch.equal()`

### Determinism
- Ensure both implementations use same random seeds (if any)
- Ensure price data is identical
- Ensure weights are identical (same stacking order)

### Logging
- Add debug logging to compare intermediate values
- Log first mismatch location for easier debugging
- Log statistics (mean, std, max diff) for non-exact matches

## Test Script Location

Create `python/benchmarks/fastpath_verification.py` (standalone, deletable) that:
1. Loads test specs
2. Runs both implementations
3. Compares outputs
4. Reports mismatches

## Success Criteria

- All unit tests pass (sensor caches, forward, scape step)
- All integration tests pass (full episodes)
- All regression tests pass (real specs)
- Performance improvement confirmed (timing logs show reduced overhead)

## Trade-offs Documented

- **MPS vs CUDA**: TorchScript may not work on MPS; eager mode fallback is acceptable
- **Memory vs Speed**: Precomputed caches use more memory but eliminate per-step computation
- **Complexity**: Fused operations are harder to debug but significantly faster



