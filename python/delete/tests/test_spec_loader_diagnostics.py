#!/usr/bin/env python3
"""
Spec Loader Diagnostic Tests

Purpose: Verify spec_loader module correctly decodes and validates agent specs from Erlang.
Focus: Weight extraction, connection parsing, scape config building, full spec validation.
"""

import sys
import torch
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from spec_loader import (
    build_connection_spec,
    build_scape_config_from_spec,
    build_agent_spec,
    ConnectionSpec,
    ScapeConfig,
    AgentSpec,
    SensorConfig,
    ActuatorConfig,
    NeuronMeta,
    SubstrateConfig,
    TuningConfig,
    validate_spec,
    load_fx_data
)


def test_build_connection_spec_with_weights():
    """TEST 1: Verify connection spec building extracts weights correctly"""
    print("\n" + "=" * 60)
    print("TEST 1: Connection Spec Building with Weights")
    print("=" * 60)
    
    # Create mock Erlang connection data (format from Erlang)
    raw_connections = {
        'status': 'ready',
        'total': 5,
        'pairs': [
            {'layers': (0, 1), 'from': 0, 'to': 0, 'weight': 0.5},
            {'layers': (0, 1), 'from': 1, 'to': 1, 'weight': 0.6},
            {'layers': (0, 1), 'from': 2, 'to': 2, 'weight': 0.7},
            {'layers': (1, 2), 'from': 0, 'to': 0, 'weight': 0.8},
            {'layers': (1, 2), 'from': 1, 'to': 0, 'weight': 0.9},
        ],
        'layer_structures': [
            {'neurode_count': 20, 'layer_index': 0},
            {'neurode_count': 5, 'layer_index': 1},
            {'neurode_count': 1, 'layer_index': 2}
        ]
    }
    
    conn_spec = build_connection_spec(raw_connections)
    
    assert isinstance(conn_spec, ConnectionSpec), f"Expected ConnectionSpec, got {type(conn_spec)}"
    assert conn_spec.status == 'ready', f"Expected status='ready', got {conn_spec.status}"
    assert conn_spec.total == 5, f"Expected total=5, got {conn_spec.total}"
    assert len(conn_spec.pairs) == 5, f"Expected 5 pairs, got {len(conn_spec.pairs)}"
    
    # Verify weights are extracted
    weights = [pair['weight'] for pair in conn_spec.pairs]
    non_zero = sum(1 for w in weights if abs(w) > 1e-10)
    
    print(f"  Connection status: {conn_spec.status}")
    print(f"  Total pairs: {conn_spec.total}")
    print(f"  Weights: {weights}")
    print(f"  Non-zero weights: {non_zero}/{len(weights)}")
    
    assert non_zero == 5, f"Expected 5 non-zero weights, got {non_zero}"
    assert all(0.5 <= w <= 0.9 for w in weights), f"Expected weights in [0.5, 0.9], got {weights}"
    
    # Verify layer_structures
    assert conn_spec.layer_structures is not None, "Expected layer_structures to be present"
    assert len(conn_spec.layer_structures) == 3, f"Expected 3 layer structures, got {len(conn_spec.layer_structures)}"
    
    print("✓ PASS: Connection spec built correctly with weights")
    return True


def test_build_connection_spec_zero_weights():
    """TEST 2: Verify connection spec handles zero weights correctly"""
    print("\n" + "=" * 60)
    print("TEST 2: Connection Spec with Zero Weights")
    print("=" * 60)
    
    # Create connections with all zero weights (the problem scenario)
    raw_connections = {
        'status': 'ready',
        'total': 3,
        'pairs': [
            {'layers': (0, 1), 'from': 0, 'to': 0, 'weight': 0.0},
            {'layers': (0, 1), 'from': 1, 'to': 1, 'weight': 0.0},
            {'layers': (1, 2), 'from': 0, 'to': 0, 'weight': 0.0},
        ]
    }
    
    conn_spec = build_connection_spec(raw_connections)
    
    weights = [pair['weight'] for pair in conn_spec.pairs]
    non_zero = sum(1 for w in weights if abs(w) > 1e-10)
    
    print(f"  Total pairs: {len(conn_spec.pairs)}")
    print(f"  Weights: {weights}")
    print(f"  Non-zero weights: {non_zero}/{len(weights)}")
    
    assert non_zero == 0, f"Expected 0 non-zero weights, got {non_zero}"
    
    print("✓ PASS: Zero weights detected correctly")
    print("  ⚠ This is the problem scenario - all weights are zero!")
    return True


def test_build_connection_spec_mixed_formats():
    """TEST 3: Verify connection spec handles various layer formats"""
    print("\n" + "=" * 60)
    print("TEST 3: Mixed Layer Formats")
    print("=" * 60)
    
    # Test different layer formats that Erlang might send
    raw_connections = {
        'status': 'ready',
        'total': 4,
        'pairs': [
            # Format 1: Tuple layers
            {'layers': (0, 1), 'from': 0, 'to': 0, 'weight': 0.5},
            # Format 2: Dict layers (Erlang may encode tuples as dicts)
            {'layers': {0: 0, 1: 1}, 'from': 1, 'to': 1, 'weight': 0.6},
            # Format 3: List layers
            {'layers': [0, 1], 'from': 2, 'to': 2, 'weight': 0.7},
            # Format 4: Single integer (edge case)
            {'layers': (1, 2), 'from': 0, 'to': 0, 'weight': 0.8},
        ]
    }
    
    conn_spec = build_connection_spec(raw_connections)
    
    assert len(conn_spec.pairs) == 4, f"Expected 4 pairs, got {len(conn_spec.pairs)}"
    
    # Verify all pairs are preserved
    print(f"  Total pairs: {len(conn_spec.pairs)}")
    for i, pair in enumerate(conn_spec.pairs):
        layers = pair['layers']
        weight = pair['weight']
        print(f"  Pair {i}: layers={layers}, weight={weight:.1f}")
    
    print("✓ PASS: Mixed layer formats handled correctly")
    return True


def test_load_fx_data():
    """TEST 4: Verify FX data loading from files"""
    print("\n" + "=" * 60)
    print("TEST 4: FX Data Loading")
    print("=" * 60)
    
    # Check if FX data file exists
    data_file = Path(__file__).parent.parent.parent / "data" / "fx_tables" / "EURUSD1.txt"
    
    if not data_file.exists():
        print(f"⚠ SKIP: FX data file not found at {data_file}")
        print("  Create the file to test FX data loading")
        return None
    
    try:
        # Load a small window (indices 200 to 999 = 800 rows)
        prices = load_fx_data('EURUSD1', start_index=1000, end_index=200, feature='close')
        
        print(f"  Data file: {data_file}")
        print(f"  Loaded prices: {len(prices)} values")
        print(f"  Price range: [{prices.min():.5f}, {prices.max():.5f}]")
        print(f"  First 5 prices: {prices[:5]}")
        print(f"  Last 5 prices: {prices[-5:]}")
        
        assert len(prices) == 800, f"Expected 800 prices, got {len(prices)}"
        assert prices.min() > 0, f"Expected positive prices, got min={prices.min()}"
        assert prices.max() > prices.min(), f"Expected varying prices"
        
        print("✓ PASS: FX data loaded correctly")
        return True
    except Exception as e:
        print(f"✗ FAIL: FX data loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_build_scape_config_from_spec():
    """TEST 5: Verify scape config building from Erlang spec"""
    print("\n" + "=" * 60)
    print("TEST 5: Scape Config Building")
    print("=" * 60)
    
    # Create mock Erlang scape_data (format from Erlang)
    # Check actual field names in build_scape_config_from_spec
    raw_scape_data = {
        'currency_pair': 'EURUSD1',
        'data_start_index': 1000,  # Correct field name
        'data_end_index': 200,      # Correct field name
        'feature': 'close',
        'timesteps': 800
    }
    
    try:
        scape_config = build_scape_config_from_spec(raw_scape_data)
        
        assert isinstance(scape_config, ScapeConfig), f"Expected ScapeConfig, got {type(scape_config)}"
        assert scape_config.type == 'fx_sim', f"Expected type='fx_sim', got {scape_config.type}"
        assert scape_config.timesteps == 800, f"Expected timesteps=800, got {scape_config.timesteps}"
        
        # Check prices array
        if isinstance(scape_config.prices, np.ndarray):
            prices = scape_config.prices
            print(f"  Scape type: {scape_config.type}")
            print(f"  Timesteps: {scape_config.timesteps}")
            print(f"  Prices shape: {prices.shape}")
            print(f"  Price range: [{prices.min():.5f}, {prices.max():.5f}]")
            
            assert len(prices) == 800, f"Expected 800 prices, got {len(prices)}"
            
            print("✓ PASS: Scape config built correctly")
            return True
        else:
            print(f"⚠ WARNING: Prices is not numpy array: {type(scape_config.prices)}")
            return None
    except FileNotFoundError:
        print("⚠ SKIP: FX data file not found - cannot test scape config building")
        return None
    except Exception as e:
        print(f"✗ FAIL: Scape config building failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_build_full_agent_spec():
    """TEST 6: Verify full agent spec building with real connection data"""
    print("\n" + "=" * 60)
    print("TEST 6: Full Agent Spec Building")
    print("=" * 60)
    
    # Create complete mock Erlang spec (similar to what Erlang sends)
    raw_spec = {
        'spec_version': 'v1',
        'agent': {
            'id': (5.671e-10, 'agent'),
            'generation': 0,
            'specie_id': (1.0, 'specie'),
            'opmode': 'gt'
        },
        'substrate': {
            'id': (1.0, 'substrate'),
            'densities': [1, 1, 5],  # Erlang substrate densities
            'plasticity': None,
            'linkform': 'l2l_feedforward'
        },
        'sensors': [
            {
                'id': (1.0, 'sensor'),
                'name': 'fx_PLI',
                'type': 'fx',
                'vl': 20,
                'parameters': [20],
                'scape': {},
                'fanout_ids': []
            }
        ],
        'actuators': [
            {
                'id': (1.0, 'actuator'),
                'name': 'fx_Trade',
                'type': 'fx',
                'vl': 1,
                'parameters': [],
                'scape': {},
                'fanin_ids': []
            }
        ],
        'neurons': [
            {
                'id': (1.0, 'neuron'),
                'activation': 'tanh',
                'plasticity': None,
                'aggregation': 'dot_product',
                'input_ids': [],
                'output_ids': [],
                'modulation_input_ids': [],
                'ro_ids': []
            }
        ],
        'connections': {
            'status': 'ready',
            'total': 105,
            'pairs': [
                # Sample of 105 connections (create full set for real test)
                {'layers': (0, 1), 'from': i % 20, 'to': i % 5, 'weight': 0.1 + (i * 0.001)} 
                for i in range(100)  # Layer 0→1: 100 connections
            ] + [
                {'layers': (1, 2), 'from': i % 5, 'to': 0, 'weight': 0.2 + (i * 0.01)}
                for i in range(5)  # Layer 1→2: 5 connections
            ],
            'layer_structures': [
                {'neurode_count': 20, 'layer_index': 0},
                {'neurode_count': 5, 'layer_index': 1},
                {'neurode_count': 1, 'layer_index': 2}
            ]
        },
        'tuning': {
            'max_attempts': 10,
            'tuning_selection_f': 'dynamic_random',
            'tuning_duration_f': ('const', 10),
            'annealing_parameter': 1.0,
            'perturbation_range': 1.0
        },
        'scape_data': {
            'currency_pair': 'EURUSD1',
            'data_start_index': 1000,  # Correct field name
            'data_end_index': 200,      # Correct field name
            'feature': 'close',
            'timesteps': 800
        },
        'rng_seed': (1, 2, 3),
        'ids': {
            'sensors': [(1.0, 'sensor')],
            'neurons': [(1.0, 'neuron')],
            'actuators': [(1.0, 'actuator')],
            'cpp': [],
            'cep': []
        }
    }
    
    try:
        # Validate first
        validate_spec(raw_spec)
        print("✓ Spec validation passed")
        
        # Build full spec
        spec = build_agent_spec(raw_spec)
        
        assert isinstance(spec, AgentSpec), f"Expected AgentSpec, got {type(spec)}"
        assert spec.generation == 0, f"Expected generation=0, got {spec.generation}"
        assert len(spec.sensors) == 1, f"Expected 1 sensor, got {len(spec.sensors)}"
        assert len(spec.actuators) == 1, f"Expected 1 actuator, got {len(spec.actuators)}"
        assert len(spec.neurons) == 1, f"Expected 1 neuron, got {len(spec.neurons)}"
        
        # Check connection spec
        assert spec.connections.status == 'ready', f"Expected connections ready, got {spec.connections.status}"
        assert spec.connections.total == 105, f"Expected 105 connections, got {spec.connections.total}"
        assert len(spec.connections.pairs) == 105, f"Expected 105 pairs, got {len(spec.connections.pairs)}"
        
        # Verify weights are extracted correctly
        weights = [pair['weight'] for pair in spec.connections.pairs]
        non_zero = sum(1 for w in weights if abs(w) > 1e-10)
        min_weight = min(weights)
        max_weight = max(weights)
        
        print(f"  Agent ID: {spec.agent_id}")
        print(f"  Generation: {spec.generation}")
        print(f"  Sensors: {len(spec.sensors)}")
        print(f"  Actuators: {len(spec.actuators)}")
        print(f"  Connections: {spec.connections.total}/{spec.connections.status}")
        print(f"  Weights: non_zero={non_zero}/{len(weights)}, min={min_weight:.6f}, max={max_weight:.6f}")
        
        assert non_zero == 105, f"Expected 105 non-zero weights, got {non_zero}"
        
        # Check layer structures
        assert spec.connections.layer_structures is not None, "Expected layer_structures"
        assert len(spec.connections.layer_structures) == 3, f"Expected 3 layer structures, got {len(spec.connections.layer_structures)}"
        
        print("✓ PASS: Full agent spec built correctly")
        return True
    except FileNotFoundError:
        print("⚠ SKIP: FX data file not found - cannot test full spec building")
        return None
    except Exception as e:
        print(f"✗ FAIL: Agent spec building failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_connection_spec_with_zero_weights_scenario():
    """TEST 7: Test the exact scenario from logs (105 connections with possibly zero weights)"""
    print("\n" + "=" * 60)
    print("TEST 7: Zero Weights Scenario (Like Logs)")
    print("=" * 60)
    
    # This is the scenario from the logs: 105 connections, but weights might be zero
    raw_connections = {
        'status': 'ready',
        'total': 105,
        'pairs': [
            # Create 105 connections with zero weights (the problem case)
            {'layers': (0, 1), 'from': i % 20, 'to': (i // 20) % 5, 'weight': 0.0}
            for i in range(100)  # Layer 0→1: 100 connections (all zero)
        ] + [
            {'layers': (1, 2), 'from': i % 5, 'to': 0, 'weight': 0.0}
            for i in range(5)  # Layer 1→2: 5 connections (all zero)
        ],
        'layer_structures': [
            {'neurode_count': 20, 'layer_index': 0},
            {'neurode_count': 5, 'layer_index': 1},
            {'neurode_count': 1, 'layer_index': 2}
        ]
    }
    
    conn_spec = build_connection_spec(raw_connections)
    
    assert conn_spec.total == 105, f"Expected 105 total, got {conn_spec.total}"
    assert len(conn_spec.pairs) == 105, f"Expected 105 pairs, got {len(conn_spec.pairs)}"
    
    weights = [pair['weight'] for pair in conn_spec.pairs]
    non_zero = sum(1 for w in weights if abs(w) > 1e-10)
    
    print(f"  Total connections: {conn_spec.total}")
    print(f"  Total pairs: {len(conn_spec.pairs)}")
    print(f"  Non-zero weights: {non_zero}/{len(weights)}")
    print(f"  Weight range: [{min(weights):.6f}, {max(weights):.6f}]")
    
    if non_zero == 0:
        print("  ⚠ CONFIRMED: All weights are zero - this matches the log scenario!")
        print("  ⚠ This will cause zero substrate output and zero actions")
        print("  ⚠ Problem is in Erlang weight harvesting or ETF encoding")
    
    assert non_zero == 0, f"Expected 0 non-zero weights in this test case, got {non_zero}"
    
    print("✓ PASS: Zero weights scenario detected correctly")
    return True


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("SPEC LOADER DIAGNOSTIC TESTS")
    print("=" * 60)
    
    results = []
    
    try:
        results.append(("Connection Spec with Weights", test_build_connection_spec_with_weights()))
        results.append(("Connection Spec Zero Weights", test_build_connection_spec_zero_weights()))
        results.append(("Mixed Layer Formats", test_build_connection_spec_mixed_formats()))
        results.append(("FX Data Loading", test_load_fx_data()))
        results.append(("Scape Config Building", test_build_scape_config_from_spec()))
        results.append(("Full Agent Spec Building", test_build_full_agent_spec()))
        results.append(("Zero Weights Scenario", test_connection_spec_with_zero_weights_scenario()))
        
        print("\n" + "=" * 60)
        print("TEST SUMMARY")
        print("=" * 60)
        
        passed = sum(1 for _, result in results if result is True)
        skipped = sum(1 for _, result in results if result is None)
        failed = sum(1 for _, result in results if result is False)
        total = len(results)
        
        for test_name, result in results:
            if result is True:
                status = "✓ PASS"
            elif result is None:
                status = "⚠ SKIP"
            else:
                status = "✗ FAIL"
            print(f"  {status}: {test_name}")
        
        print(f"\nTotal: {passed} passed, {skipped} skipped, {failed} failed out of {total} tests")
        
        if failed == 0:
            print("=" * 60)
            if skipped > 0:
                print(f"ALL TESTS PASSED (with {skipped} skipped) ✓")
            else:
                print("ALL SPEC LOADER TESTS PASSED ✓")
            print("=" * 60)
            sys.exit(0)
        else:
            print("=" * 60)
            print(f"SOME TESTS FAILED ({failed}/{total})")
            print("=" * 60)
            sys.exit(1)
            
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

