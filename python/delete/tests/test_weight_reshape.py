#!/usr/bin/env python3
"""
Test script to verify weight matrix reshaping is correct.

This tests that the Erlang row-major order is correctly converted to PyTorch format.
"""

import torch

def test_weight_reshape():
    """
    Test that weight reshaping matches expected behavior.
    
    Erlang produces weights in this order (for 2x3 matrix):
    (from0,to0), (from0,to1), (from0,to2), (from1,to0), (from1,to1), (from1,to2)
    
    This should become a PyTorch matrix W of shape [to_dim=3, from_dim=2]:
    Row 0: [weight(from0→to0), weight(from1→to0)]
    Row 1: [weight(from0→to1), weight(from1→to1)]
    Row 2: [weight(from0→to2), weight(from1→to2)]
    """
    
    # Simulated Erlang output for 2 from neurons → 3 to neurons
    from_dim = 2
    to_dim = 3
    
    # Erlang order: (from0,to0), (from0,to1), (from0,to2), (from1,to0), (from1,to1), (from1,to2)
    erlang_weights = [
        1.0,  # from0 → to0
        2.0,  # from0 → to1
        3.0,  # from0 → to2
        4.0,  # from1 → to0
        5.0,  # from1 → to1
        6.0,  # from1 → to2
    ]
    
    # OLD (BUGGY) METHOD: Direct reshape to [to_dim, from_dim]
    weights_tensor = torch.tensor(erlang_weights)
    W_buggy = weights_tensor.reshape(to_dim, from_dim)
    
    print("BUGGY METHOD (direct reshape to [to_dim, from_dim]):")
    print(f"W_buggy shape: {W_buggy.shape}")
    print(f"W_buggy:\n{W_buggy}")
    print()
    
    # NEW (CORRECT) METHOD: Reshape to [from_dim, to_dim] then transpose
    W_correct = weights_tensor.reshape(from_dim, to_dim).T
    
    print("CORRECT METHOD (reshape to [from_dim, to_dim] then transpose):")
    print(f"W_correct shape: {W_correct.shape}")
    print(f"W_correct:\n{W_correct}")
    print()
    
    # Expected result:
    # Row 0 (to0): [1.0 (from0→to0), 4.0 (from1→to0)]
    # Row 1 (to1): [2.0 (from0→to1), 5.0 (from1→to1)]
    # Row 2 (to2): [3.0 (from0→to2), 6.0 (from1→to2)]
    expected = torch.tensor([
        [1.0, 4.0],
        [2.0, 5.0],
        [3.0, 6.0]
    ])
    
    print("EXPECTED:")
    print(f"Expected shape: {expected.shape}")
    print(f"Expected:\n{expected}")
    print()
    
    # Test forward pass
    input_vec = torch.tensor([10.0, 20.0])  # from0=10, from1=20
    
    output_buggy = torch.matmul(W_buggy, input_vec)
    output_correct = torch.matmul(W_correct, input_vec)
    
    # Expected output:
    # to0 = 1.0*10 + 4.0*20 = 10 + 80 = 90
    # to1 = 2.0*10 + 5.0*20 = 20 + 100 = 120
    # to2 = 3.0*10 + 6.0*20 = 30 + 120 = 150
    expected_output = torch.tensor([90.0, 120.0, 150.0])
    
    print("FORWARD PASS TEST:")
    print(f"Input: {input_vec}")
    print(f"Output (buggy):   {output_buggy}")
    print(f"Output (correct): {output_correct}")
    print(f"Expected output:  {expected_output}")
    print()
    
    # Verify
    if torch.allclose(W_correct, expected):
        print("✓ Weight matrix reshape is CORRECT")
    else:
        print("✗ Weight matrix reshape is WRONG")
    
    if torch.allclose(output_correct, expected_output):
        print("✓ Forward pass output is CORRECT")
    else:
        print("✗ Forward pass output is WRONG")
    
    if torch.allclose(output_buggy, expected_output):
        print("✗ Buggy method produces correct output (unexpected!)")
    else:
        print("✓ Buggy method produces wrong output (as expected)")

if __name__ == "__main__":
    test_weight_reshape()
