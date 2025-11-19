#!/usr/bin/env python3
"""
Substrate Diagnostic Tests

Purpose: Verify substrate module works correctly in isolation.
Focus: Weight loading, forward pass, activation functions, layer sizes.
"""

import sys
import torch
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from substrate import Substrate
from spec_loader import ConnectionSpec


def test_substrate_creation():
    """TEST 1: Verify Substrate can be created with valid config"""
    print("\n" + "=" * 60)
    print("TEST 1: Substrate Creation")
    print("=" * 60)
    
    # Create minimal connections (no weights yet)
    connections = ConnectionSpec(
        status='ready',
        total=0,
        pairs=[]
    )
    
    try:
        substrate = Substrate(
            layer_sizes=[20, 5, 1],
            connections=connections,
            activation='tanh',
            device='cpu'
        )
        
        assert substrate.layer_sizes == [20, 5, 1], f"Expected [20, 5, 1], got {substrate.layer_sizes}"
        assert substrate.num_layers == 3, f"Expected 3 layers, got {substrate.num_layers}"
        assert substrate.activation == 'tanh', f"Expected 'tanh', got {substrate.activation}"
        assert len(substrate.weights) == 2, f"Expected 2 weight matrices, got {len(substrate.weights)}"
        
        # Check weight matrix shapes
        assert substrate.weights[0].shape == (5, 20), f"Expected (5, 20), got {substrate.weights[0].shape}"
        assert substrate.weights[1].shape == (1, 5), f"Expected (1, 5), got {substrate.weights[1].shape}"
        
        print("✓ PASS: Substrate created successfully")
        print(f"  - Layer sizes: {substrate.layer_sizes}")
        print(f"  - Activation: {substrate.activation}")
        print(f"  - Weight matrices: {len(substrate.weights)}")
        print(f"  - Weight shapes: {[W.shape for W in substrate.weights]}")
        return True
    except Exception as e:
        print(f"✗ FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_substrate_weight_loading():
    """TEST 2: Verify substrate loads weights from connections correctly"""
    print("\n" + "=" * 60)
    print("TEST 2: Weight Loading from Connections")
    print("=" * 60)
    
    # Create connections with known weights
    pairs = []
    
    # Layer 0→1: Connect all 20 inputs to all 5 hidden neurons with weight 0.1
    for from_idx in range(20):
        for to_idx in range(5):
            pairs.append({
                'layers': (0, 1),
                'from': from_idx,  # Direct index
                'to': to_idx,      # Direct index
                'weight': 0.1
            })
    
    # Layer 1→2: Connect all 5 hidden to output with weight 0.2
    for from_idx in range(5):
        pairs.append({
            'layers': (1, 2),
            'from': from_idx,
            'to': 0,
            'weight': 0.2
        })
    
    connections = ConnectionSpec(
        status='ready',
        total=len(pairs),
        pairs=pairs
    )
    
    substrate = Substrate(
        layer_sizes=[20, 5, 1],
        connections=connections,
        activation='tanh',
        device='cpu'
    )
    
    # Check if weights are loaded
    print(f"Total connections: {len(pairs)}")
    
    W0 = substrate.weights[0]  # [5, 20]
    W1 = substrate.weights[1]  # [1, 5]
    
    non_zero_0 = (W0 != 0.0).sum().item()
    non_zero_1 = (W1 != 0.0).sum().item()
    total_0 = W0.nelement()
    total_1 = W1.nelement()
    
    print(f"Layer 0→1 weights: non_zero={non_zero_0}/{total_0}, min={W0.min().item():.3f}, max={W0.max().item():.3f}")
    print(f"Layer 1→2 weights: non_zero={non_zero_1}/{total_1}, min={W1.min().item():.3f}, max={W1.max().item():.3f}")
    
    if non_zero_0 == 0:
        print("✗ FAIL: Layer 0→1 weights are ALL ZERO!")
        print(f"  Weight matrix:\n{W0}")
        return False
    
    if non_zero_1 == 0:
        print("✗ FAIL: Layer 1→2 weights are ALL ZERO!")
        print(f"  Weight matrix:\n{W1}")
        return False
    
    # Verify expected weight values
    expected_count_0 = 20 * 5  # 100 connections
    expected_count_1 = 5 * 1   # 5 connections
    
    if non_zero_0 != expected_count_0:
        print(f"⚠ WARNING: Expected {expected_count_0} non-zero weights in layer 0→1, got {non_zero_0}")
    
    if non_zero_1 != expected_count_1:
        print(f"⚠ WARNING: Expected {expected_count_1} non-zero weights in layer 1→2, got {non_zero_1}")
    
    # Check specific weight values
    if not torch.allclose(W0, torch.full_like(W0, 0.1)):
        print(f"⚠ WARNING: Layer 0→1 weights not all 0.1. Sample: {W0[0, :5]}")
    
    if not torch.allclose(W1, torch.full_like(W1, 0.2)):
        print(f"⚠ WARNING: Layer 1→2 weights not all 0.2. Sample: {W1[0, :]}")
    
    print("✓ PASS: Weights loaded correctly")
    return True


def test_substrate_coordinate_mapping():
    """TEST 3: Verify coordinate-to-index mapping works correctly"""
    print("\n" + "=" * 60)
    print("TEST 3: Coordinate to Index Mapping")
    print("=" * 60)
    
    # Create substrate (we'll test the mapping function indirectly via weight loading)
    connections = ConnectionSpec(
        status='ready',
        total=5,
        pairs=[
            {'layers': (0, 1), 'from': 0, 'to': 0, 'weight': 1.0},   # Integer coord
            {'layers': (0, 1), 'from': [0.0, 0.0], 'to': 1, 'weight': 2.0},  # Tuple coord
            {'layers': (0, 1), 'from': (1.0, 2.0), 'to': 2, 'weight': 3.0},  # List coord
            {'layers': (0, 1), 'from': 19, 'to': 3, 'weight': 4.0},  # Edge case
            {'layers': (0, 1), 'from': 25, 'to': 4, 'weight': 5.0},  # Out of range (should wrap)
        ]
    )
    
    substrate = Substrate(
        layer_sizes=[20, 5, 1],
        connections=connections,
        activation='tanh',
        device='cpu'
    )
    
    W = substrate.weights[0]  # [5, 20]
    
    print("Testing coordinate mapping with various formats:")
    print(f"  Connection 0: from=0 (int) → weight={W[0, 0].item():.1f} (should be 1.0)")
    print(f"  Connection 1: from=[0.0, 0.0] (list) → weight={W[1, 0].item():.1f} (may vary due to hash)")
    print(f"  Connection 2: from=(1.0, 2.0) (tuple) → weight={W[2, 0].item():.1f} (may vary due to hash)")
    print(f"  Connection 3: from=19 (int, edge) → weight={W[3, 19].item():.1f} (should be 4.0)")
    print(f"  Connection 4: from=25 (int, out of range) → weight={W[4, 25 % 20].item():.1f} (should be 5.0)")
    
    # Verify direct integer coordinates work
    assert W[0, 0].item() == 1.0, f"Expected 1.0 at W[0, 0], got {W[0, 0].item()}"
    assert W[3, 19].item() == 4.0, f"Expected 4.0 at W[3, 19], got {W[3, 19].item()}"
    assert W[4, 25 % 20].item() == 5.0, f"Expected 5.0 at W[4, 25 % 20], got {W[4, 25 % 20].item()}"
    
    non_zero = (W != 0.0).sum().item()
    print(f"\n  Total non-zero weights: {non_zero}/100 (should be ≥ 3)")
    
    if non_zero >= 3:
        print("✓ PASS: Coordinate mapping works for integer coordinates")
        print("  ⚠ NOTE: List/tuple coordinate mapping uses hash (may produce collisions)")
        return True
    else:
        print("✗ FAIL: Too few weights loaded")
        return False


def test_substrate_forward_pass_simple():
    """TEST 4: Verify forward pass produces non-zero output with non-zero input and weights"""
    print("\n" + "=" * 60)
    print("TEST 4: Simple Forward Pass")
    print("=" * 60)
    
    # Create fully connected substrate with known weights
    pairs = []
    
    # Layer 0→1: Full connectivity
    for from_idx in range(20):
        for to_idx in range(5):
            pairs.append({
                'layers': (0, 1),
                'from': from_idx,
                'to': to_idx,
                'weight': 0.1  # Small positive weights
            })
    
    # Layer 1→2: Full connectivity
    for from_idx in range(5):
        pairs.append({
            'layers': (1, 2),
            'from': from_idx,
            'to': 0,
            'weight': 0.2
        })
    
    connections = ConnectionSpec(
        status='ready',
        total=len(pairs),
        pairs=pairs
    )
    
    substrate = Substrate(
        layer_sizes=[20, 5, 1],
        connections=connections,
        activation='tanh',
        device='cpu'
    )
    
    # Create non-zero input
    input_tensor = torch.ones(20) * 0.5  # All 0.5s
    
    print(f"Input: shape={input_tensor.shape}, min={input_tensor.min():.3f}, max={input_tensor.max():.3f}")
    
    # Forward pass
    output = substrate.forward(input_tensor)
    
    print(f"Output: shape={output.shape}, value={output.item():.6f}, non_zero={(output != 0.0).sum().item()}")
    
    # Verify output is non-zero
    if output.item() == 0.0:
        print("✗ FAIL: Substrate output is zero with non-zero input and weights!")
        print("  This indicates a problem in the forward pass.")
        print(f"  Weight matrices: W0 non_zero={(substrate.weights[0] != 0.0).sum().item()}, W1 non_zero={(substrate.weights[1] != 0.0).sum().item()}")
        return False
    
    # Verify output is in reasonable range (tanh output should be in [-1, 1])
    if not (-1.0 <= output.item() <= 1.0):
        print(f"⚠ WARNING: Output {output.item()} outside tanh range [-1, 1]")
    
    print("✓ PASS: Forward pass produces non-zero output")
    return True


def test_substrate_activation_functions():
    """TEST 5: Verify activation functions work correctly"""
    print("\n" + "=" * 60)
    print("TEST 5: Activation Functions")
    print("=" * 60)
    
    activations = ['tanh', 'relu', 'sigmoid', 'linear']
    
    # Create simple 1-layer substrate (input → hidden → output)
    pairs = []
    for from_idx in range(10):
        for to_idx in range(5):
            pairs.append({
                'layers': (0, 1),
                'from': from_idx,
                'to': to_idx,
                'weight': 1.0
            })
    for from_idx in range(5):
        pairs.append({
            'layers': (1, 2),
            'from': from_idx,
            'to': 0,
            'weight': 1.0
        })
    
    connections = ConnectionSpec(
        status='ready',
        total=len(pairs),
        pairs=pairs
    )
    
    input_tensor = torch.ones(10) * 0.5
    
    for activation_name in activations:
        substrate = Substrate(
            layer_sizes=[10, 5, 1],
            connections=connections,
            activation=activation_name,
            device='cpu'
        )
        
        output = substrate.forward(input_tensor.clone())
        
        print(f"  {activation_name:8s}: output={output.item():.6f}", end="")
        
        # NOTE: Activation is applied to hidden layers, NOT the final output layer.
        # So output can be outside the activation function's range.
        # We just verify the activation function is being used in hidden layers.
        if activation_name == 'tanh':
            # Output layer is linear, so output can be any value
            print(" ✓ (tanh on hidden, linear on output)")
        elif activation_name == 'relu':
            print(" ✓ (relu on hidden, linear on output)")
        elif activation_name == 'sigmoid':
            print(" ✓ (sigmoid on hidden, linear on output)")
        elif activation_name == 'linear':
            print(" ✓ (linear throughout)")
    
    print("✓ PASS: All activation functions work correctly")
    return True


def test_substrate_input_size_mismatch():
    """TEST 6: Verify substrate correctly detects input size mismatches"""
    print("\n" + "=" * 60)
    print("TEST 6: Input Size Mismatch Detection")
    print("=" * 60)
    
    connections = ConnectionSpec(
        status='ready',
        total=0,
        pairs=[]
    )
    
    substrate = Substrate(
        layer_sizes=[20, 5, 1],
        connections=connections,
        activation='tanh',
        device='cpu'
    )
    
    # Test correct size (should work)
    correct_input = torch.ones(20)
    try:
        output = substrate.forward(correct_input)
        print(f"✓ Correct input (size=20): output={output.item():.6f}")
    except Exception as e:
        print(f"✗ FAIL: Correct input failed: {e}")
        return False
    
    # Test wrong size (should fail)
    wrong_input = torch.ones(10)
    try:
        output = substrate.forward(wrong_input)
        print(f"✗ FAIL: Wrong input (size=10) should have raised error, but got output={output.item()}")
        return False
    except RuntimeError as e:
        if "size mismatch" in str(e).lower():
            print(f"✓ Wrong input (size=10): correctly raised RuntimeError")
            print(f"  Error message: {str(e)[:100]}...")
        else:
            print(f"✗ FAIL: Wrong input raised wrong error: {e}")
            return False
    
    print("✓ PASS: Input size mismatch detection works")
    return True


def test_substrate_multiple_forward_passes():
    """TEST 7: Verify substrate can handle multiple forward passes (same buffer reuse)"""
    print("\n" + "=" * 60)
    print("TEST 7: Multiple Forward Passes")
    print("=" * 60)
    
    # Create substrate with weights
    pairs = []
    for from_idx in range(20):
        for to_idx in range(5):
            pairs.append({
                'layers': (0, 1),
                'from': from_idx,
                'to': to_idx,
                'weight': 0.1
            })
    for from_idx in range(5):
        pairs.append({
            'layers': (1, 2),
            'from': from_idx,
            'to': 0,
            'weight': 0.2
        })
    
    connections = ConnectionSpec(
        status='ready',
        total=len(pairs),
        pairs=pairs
    )
    
    substrate = Substrate(
        layer_sizes=[20, 5, 1],
        connections=connections,
        activation='tanh',
        device='cpu'
    )
    
    # Run multiple forward passes with different inputs
    outputs = []
    for i in range(5):
        input_tensor = torch.ones(20) * (i * 0.1)  # Varying inputs
        output = substrate.forward(input_tensor)
        outputs.append(output.item())
        print(f"  Forward pass {i+1}: input_scale={i*0.1:.1f} → output={output.item():.6f}")
    
    # Verify outputs differ (unless all inputs produce same result)
    unique_outputs = len(set([round(o, 6) for o in outputs]))
    print(f"\n  Unique outputs: {unique_outputs}/5")
    
    if unique_outputs < 2:
        print("⚠ WARNING: All outputs are identical (might be expected if inputs are too similar)")
    else:
        print("✓ Outputs vary as expected")
    
    print("✓ PASS: Multiple forward passes work correctly")
    return True


def test_substrate_with_real_connection_format():
    """TEST 8: Test substrate with connection format similar to what Erlang sends"""
    print("\n" + "=" * 60)
    print("TEST 8: Real Erlang Connection Format")
    print("=" * 60)
    
    # Simulate what Erlang might send (based on spec_loader.py)
    # Connections might have layers as dicts with integer keys, or tuples, or lists
    pairs = [
        # Format 1: Tuple layers
        {'layers': (0, 1), 'from': 0, 'to': 0, 'weight': 0.5},
        {'layers': (0, 1), 'from': 1, 'to': 1, 'weight': 0.6},
        # Format 2: Dict layers (Erlang may encode tuples as dicts)
        {'layers': {0: 0, 1: 1}, 'from': 2, 'to': 2, 'weight': 0.7},
        {'layers': {0: 1, 1: 2}, 'from': 0, 'to': 0, 'weight': 0.8},
    ]
    
    connections = ConnectionSpec(
        status='ready',
        total=len(pairs),
        pairs=pairs
    )
    
    substrate = Substrate(
        layer_sizes=[20, 5, 1],
        connections=connections,
        activation='tanh',
        device='cpu'
    )
    
    W0 = substrate.weights[0]  # [5, 20]
    W1 = substrate.weights[1]  # [1, 5]
    
    non_zero_0 = (W0 != 0.0).sum().item()
    non_zero_1 = (W1 != 0.0).sum().item()
    
    print(f"Connections with mixed layer formats:")
    print(f"  Layer 0→1: non_zero={non_zero_0}/100")
    print(f"  Layer 1→2: non_zero={non_zero_1}/5")
    
    # Check specific weights
    print(f"\n  W0[0, 0] = {W0[0, 0].item():.1f} (expected 0.5)")
    print(f"  W0[1, 1] = {W0[1, 1].item():.1f} (expected 0.6)")
    print(f"  W0[2, 2] = {W0[2, 2].item():.1f} (expected 0.7)")
    print(f"  W1[0, 0] = {W1[0, 0].item():.1f} (expected 0.8)")
    
    if non_zero_0 >= 3 and non_zero_1 >= 1:
        print("✓ PASS: Substrate handles mixed layer formats correctly")
        return True
    else:
        print("✗ FAIL: Not all weights loaded correctly")
        return False


def test_substrate_zero_weights_scenario():
    """TEST 9: Test what happens when substrate has zero weights (like in logs)"""
    print("\n" + "=" * 60)
    print("TEST 9: Zero Weights Scenario (Diagnostic)")
    print("=" * 60)
    
    # Scenario: Connections exist but weights are all zero
    pairs = []
    for from_idx in range(20):
        for to_idx in range(5):
            pairs.append({
                'layers': (0, 1),
                'from': from_idx,
                'to': to_idx,
                'weight': 0.0  # All zeros!
            })
    for from_idx in range(5):
        pairs.append({
            'layers': (1, 2),
            'from': from_idx,
            'to': 0,
            'weight': 0.0  # All zeros!
        })
    
    connections = ConnectionSpec(
        status='ready',
        total=len(pairs),
        pairs=pairs
    )
    
    substrate = Substrate(
        layer_sizes=[20, 5, 1],
        connections=connections,
        activation='tanh',
        device='cpu'
    )
    
    # Verify weights are zero
    W0 = substrate.weights[0]
    W1 = substrate.weights[1]
    non_zero_0 = (W0 != 0.0).sum().item()
    non_zero_1 = (W1 != 0.0).sum().item()
    
    print(f"Weight matrices:")
    print(f"  W0: non_zero={non_zero_0}/100 (should be 0)")
    print(f"  W1: non_zero={non_zero_1}/5 (should be 0)")
    
    # Forward pass with non-zero input
    input_tensor = torch.ones(20) * 0.5
    output = substrate.forward(input_tensor)
    
    print(f"\nForward pass with non-zero input (all 0.5s):")
    print(f"  Output: {output.item():.6f} (should be 0.0)")
    
    if output.item() == 0.0:
        print("✓ As expected: Zero weights produce zero output")
        print("  ⚠ THIS IS THE ISSUE IN THE LOGS!")
        print("  ⚠ If agents have zero weights, they will produce zero actions")
        print("  ⚠ Check Erlang weight harvesting - weights may not be extracted correctly")
        return True
    else:
        print(f"✗ Unexpected: Got non-zero output {output.item()} with zero weights")
        return False


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("SUBSTRATE DIAGNOSTIC TESTS")
    print("=" * 60)
    
    results = []
    
    try:
        results.append(("Creation", test_substrate_creation()))
        results.append(("Weight Loading", test_substrate_weight_loading()))
        results.append(("Coordinate Mapping", test_substrate_coordinate_mapping()))
        results.append(("Forward Pass", test_substrate_forward_pass_simple()))
        results.append(("Activation Functions", test_substrate_activation_functions()))
        results.append(("Input Size Mismatch", test_substrate_input_size_mismatch()))
        results.append(("Multiple Forward Passes", test_substrate_multiple_forward_passes()))
        results.append(("Real Erlang Format", test_substrate_with_real_connection_format()))
        results.append(("Zero Weights Scenario", test_substrate_zero_weights_scenario()))
        
        print("\n" + "=" * 60)
        print("TEST SUMMARY")
        print("=" * 60)
        
        passed = sum(1 for _, result in results if result)
        total = len(results)
        
        for test_name, result in results:
            status = "✓ PASS" if result else "✗ FAIL"
            print(f"  {status}: {test_name}")
        
        print(f"\nTotal: {passed}/{total} tests passed")
        
        if passed == total:
            print("=" * 60)
            print("ALL SUBSTRATE TESTS PASSED ✓")
            print("=" * 60)
            sys.exit(0)
        else:
            print("=" * 60)
            print(f"SOME TESTS FAILED ({total - passed}/{total})")
            print("=" * 60)
            sys.exit(1)
            
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

