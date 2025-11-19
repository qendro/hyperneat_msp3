#!/usr/bin/env python3
"""
Actuator Diagnostic Tests

Purpose: Verify actuator module works correctly in isolation.
Focus: Action computation, clamping, trade signal generation.
"""

import sys
import torch
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from actuator import create_actuator, Actuator


def test_actuator_creation():
    """TEST 1: Verify actuator can be created with valid config"""
    print("\n" + "=" * 60)
    print("TEST 1: Actuator Creation")
    print("=" * 60)
    
    config = {
        'name': 'fx_Trade',
        'vl': 1,
        'parameters': []
    }
    
    try:
        actuator = create_actuator(config, device='cpu')
        assert isinstance(actuator, Actuator), f"Expected Actuator, got {type(actuator)}"
        assert actuator.vl == 1, f"Expected VL=1, got {actuator.vl}"
        assert actuator.name == 'fx_Trade', f"Expected name='fx_Trade', got {actuator.name}"
        print("✓ PASS: Actuator created successfully")
        print(f"  - Name: {actuator.name}")
        print(f"  - VL: {actuator.vl}")
        print(f"  - Device: {actuator.device}")
        return actuator
    except Exception as e:
        print(f"✗ FAIL: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_actuator_action_clamping():
    """TEST 2: Verify actuator clamps actions to valid range"""
    print("\n" + "=" * 60)
    print("TEST 2: Action Clamping")
    print("=" * 60)
    
    config = {
        'name': 'fx_Trade',
        'vl': 1,
        'parameters': []
    }
    
    actuator = create_actuator(config, device='cpu')
    
    # Test various substrate outputs
    test_cases = [
        (torch.tensor([0.0]), 0.0, "zero"),
        (torch.tensor([0.5]), 0.5, "positive"),
        (torch.tensor([1.0]), 1.0, "max"),
        (torch.tensor([-0.5]), -0.5, "negative"),
        (torch.tensor([-1.0]), -1.0, "min"),
        (torch.tensor([2.0]), 1.0, "above max (clamped)"),
        (torch.tensor([-2.0]), -1.0, "below min (clamped)"),
        (torch.tensor([10.0]), 1.0, "far above max (clamped)"),
        (torch.tensor([-10.0]), -1.0, "far below min (clamped)"),
    ]
    
    print("Testing action clamping:")
    all_passed = True
    for substrate_output, expected_action, description in test_cases:
        actuator.act(substrate_output)
        action = actuator.get_action_scalar()
        
        # Actions should be in [-1, 1] range (tanh clamping)
        in_range = -1.0 <= action <= 1.0
        
        print(f"  Input={substrate_output.item():6.1f}, Action={action:.6f}, Expected~{expected_action:.1f} ({description})", end="")
        
        if not in_range:
            print(f" ✗ OUT OF RANGE!")
            all_passed = False
        else:
            # Check if clamping is working (tanh is asymptotic, so values approach ±1)
            if substrate_output.item() > 1.0:
                # For inputs > 1.0, tanh should approach 1.0 (not exact)
                if abs(substrate_output.item()) <= 2.0:
                    # For inputs in [1, 2], tanh output should be > 0.96 (asymptotic)
                    if abs(action) > 0.96:
                        print(" ✓")
                    else:
                        print(f" ✗ tanh output too small: {action:.6f} (should be > 0.96)")
                        all_passed = False
                else:
                    # For inputs >> 1, tanh should be very close to ±1
                    if abs(abs(action) - 1.0) < 1e-5:
                        print(" ✓")
                    else:
                        print(f" ✗ tanh output should be ±1.0, got {action:.6f}")
                        all_passed = False
            elif substrate_output.item() < -1.0:
                # For inputs < -1.0, tanh should approach -1.0 (not exact)
                if abs(substrate_output.item()) <= 2.0:
                    # For inputs in [-2, -1], tanh output should be < -0.96 (asymptotic)
                    if abs(action) > 0.96:
                        print(" ✓")
                    else:
                        print(f" ✗ tanh output too small: {action:.6f} (should be < -0.96)")
                        all_passed = False
                else:
                    # For inputs << -1, tanh should be very close to -1
                    if abs(abs(action) - 1.0) < 1e-5:
                        print(" ✓")
                    else:
                        print(f" ✗ tanh output should be ±1.0, got {action:.6f}")
                        all_passed = False
            else:
                # Values in [-1, 1] should pass through (tanh applied)
                print(" ✓")
    
    if all_passed:
        print("✓ PASS: All actions are in valid range")
        return True
    else:
        print("✗ FAIL: Some actions out of range")
        return False


def test_actuator_trade_signals():
    """TEST 3: Verify actuator generates trade signals correctly"""
    print("\n" + "=" * 60)
    print("TEST 3: Trade Signal Generation")
    print("=" * 60)
    
    config = {
        'name': 'fx_Trade',
        'vl': 1,
        'parameters': []
    }
    
    actuator = create_actuator(config, device='cpu')
    
    # Trading rules:
    # - action > 0.5: Buy signal
    # - action < -0.5: Sell signal
    # - else: Hold (no trade)
    
    # NOTE: Thresholds are checked AFTER tanh is applied.
    # So we need inputs that, after tanh, produce actions > 0.5 or < -0.5
    # tanh(0.55) ≈ 0.50, tanh(0.6) ≈ 0.54, tanh(0.7) ≈ 0.60
    # tanh(-0.55) ≈ -0.50, tanh(-0.6) ≈ -0.54, tanh(-0.7) ≈ -0.60
    test_cases = [
        (torch.tensor([0.8]), True, False, "BUY (> 0.5)"),
        (torch.tensor([0.7]), True, False, "BUY (> 0.5)"),
        (torch.tensor([0.6]), True, False, "BUY (> 0.5)"),
        # NOTE: tanh(0.55) ≈ 0.501, which is > 0.5, so it triggers BUY
        # Use 0.54 instead to test edge case (tanh(0.54) ≈ 0.49 < 0.5)
        (torch.tensor([0.54]), False, False, "HOLD (tanh(0.54) ≈ 0.49 < 0.5)"),
        (torch.tensor([0.5]), False, False, "HOLD (< 0.5)"),
        (torch.tensor([0.4]), False, False, "HOLD (< 0.5, > -0.5)"),
        (torch.tensor([0.0]), False, False, "HOLD (zero)"),
        (torch.tensor([-0.4]), False, False, "HOLD (> -0.5)"),
        (torch.tensor([-0.5]), False, False, "HOLD (> -0.5)"),
        # NOTE: tanh(-0.55) ≈ -0.501, which is < -0.5, so it triggers SELL
        # Use -0.54 instead to test edge case (tanh(-0.54) ≈ -0.49 > -0.5)
        (torch.tensor([-0.54]), False, False, "HOLD (tanh(-0.54) ≈ -0.49 > -0.5)"),
        (torch.tensor([-0.6]), False, True, "SELL (< -0.5)"),
        (torch.tensor([-0.7]), False, True, "SELL (< -0.5)"),
        (torch.tensor([-0.8]), False, True, "SELL (< -0.5)"),
    ]
    
    print("Testing trade signal generation:")
    all_passed = True
    for substrate_output, expect_buy, expect_sell, description in test_cases:
        actuator.act(substrate_output)
        action = actuator.get_action_scalar()
        
        is_buy = action > 0.5
        is_sell = action < -0.5
        is_hold = not (is_buy or is_sell)
        
        print(f"  Action={action:6.3f} → ", end="")
        
        if expect_buy:
            if is_buy:
                print(f"BUY ✓ ({description})")
            else:
                print(f"BUY ✗ Expected BUY, got {'SELL' if is_sell else 'HOLD'}")
                all_passed = False
        elif expect_sell:
            if is_sell:
                print(f"SELL ✓ ({description})")
            else:
                print(f"SELL ✗ Expected SELL, got {'BUY' if is_buy else 'HOLD'}")
                all_passed = False
        else:
            if is_hold:
                print(f"HOLD ✓ ({description})")
            else:
                print(f"HOLD ✗ Expected HOLD, got {'BUY' if is_buy else 'SELL'}")
                all_passed = False
    
    if all_passed:
        print("✓ PASS: Trade signals generated correctly")
        return True
    else:
        print("✗ FAIL: Incorrect trade signals")
        return False


def test_actuator_with_zero_substrate_output():
    """TEST 4: Verify actuator behavior with zero substrate output"""
    print("\n" + "=" * 60)
    print("TEST 4: Zero Substrate Output (Problem Scenario)")
    print("=" * 60)
    
    config = {
        'name': 'fx_Trade',
        'vl': 1,
        'parameters': []
    }
    
    actuator = create_actuator(config, device='cpu')
    
    # This is the scenario from the logs: substrate outputs zero
    substrate_output = torch.tensor([0.0])
    actuator.act(substrate_output)
    action = actuator.get_action_scalar()
    
    print(f"  Substrate output: {substrate_output.item():.6f}")
    print(f"  Action: {action:.6f}")
    print(f"  Trade signal: {'BUY' if action > 0.5 else 'SELL' if action < -0.5 else 'HOLD'}")
    
    # Zero input should produce zero or near-zero output (tanh(0) = 0)
    assert abs(action) < 1e-5, f"Expected action ≈ 0.0 for zero input, got {action}"
    
    # Zero action means no trade (HOLD)
    is_trade = action > 0.5 or action < -0.5
    assert not is_trade, f"Zero action should not trigger trade"
    
    print("✓ PASS: Zero substrate output produces HOLD (no trade)")
    print("  ⚠ This matches the log scenario - zero actions → no trades → zero fitness")
    return True


def test_actuator_multiple_actions():
    """TEST 5: Verify actuator handles multiple action calls correctly"""
    print("\n" + "=" * 60)
    print("TEST 5: Multiple Action Calls")
    print("=" * 60)
    
    config = {
        'name': 'fx_Trade',
        'vl': 1,
        'parameters': []
    }
    
    actuator = create_actuator(config, device='cpu')
    
    # Simulate episode with varying substrate outputs
    substrate_outputs = [
        torch.tensor([0.0]),
        torch.tensor([0.3]),
        torch.tensor([0.7]),  # BUY
        torch.tensor([0.8]),  # BUY
        torch.tensor([0.2]),
        torch.tensor([-0.7]),  # SELL
        torch.tensor([-0.3]),
    ]
    
    actions = []
    trades = []
    
    print("Testing multiple actions in sequence:")
    for i, substrate_output in enumerate(substrate_outputs):
        actuator.act(substrate_output)
        action = actuator.get_action_scalar()
        actions.append(action)
        
        is_buy = action > 0.5
        is_sell = action < -0.5
        trade_signal = 'BUY' if is_buy else 'SELL' if is_sell else 'HOLD'
        trades.append(trade_signal)
        
        print(f"  Step {i}: substrate={substrate_output.item():5.1f} → action={action:6.3f} → {trade_signal}")
    
    # Verify actions are in valid range
    all_valid = all(-1.0 <= a <= 1.0 for a in actions)
    assert all_valid, f"All actions must be in [-1, 1], got {actions}"
    
    # Count trades
    buy_count = sum(1 for t in trades if t == 'BUY')
    sell_count = sum(1 for t in trades if t == 'SELL')
    hold_count = sum(1 for t in trades if t == 'HOLD')
    
    print(f"\n  Trade summary: BUY={buy_count}, SELL={sell_count}, HOLD={hold_count}")
    
    assert buy_count == 2, f"Expected 2 BUY signals, got {buy_count}"
    assert sell_count == 1, f"Expected 1 SELL signal, got {sell_count}"
    assert hold_count == 4, f"Expected 4 HOLD signals, got {hold_count}"
    
    print("✓ PASS: Multiple actions handled correctly")
    return True


def test_actuator_reset():
    """TEST 6: Verify actuator reset works correctly"""
    print("\n" + "=" * 60)
    print("TEST 6: Actuator Reset")
    print("=" * 60)
    
    config = {
        'name': 'fx_Trade',
        'vl': 1,
        'parameters': []
    }
    
    actuator = create_actuator(config, device='cpu')
    
    # Set some action
    actuator.act(torch.tensor([0.8]))
    action_before = actuator.get_action_scalar()
    print(f"  Action before reset: {action_before:.6f}")
    
    # Reset
    actuator.reset()
    action_after = actuator.get_action_scalar()
    print(f"  Action after reset: {action_after:.6f}")
    
    # After reset, action should be zero (or reset state)
    assert abs(action_after) < 1e-5, f"Expected action ≈ 0.0 after reset, got {action_after}"
    
    print("✓ PASS: Actuator reset works correctly")
    return True


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("ACTUATOR DIAGNOSTIC TESTS")
    print("=" * 60)
    
    results = []
    
    try:
        actuator = test_actuator_creation()
        if actuator is None:
            print("\n✗ FAILED: Cannot proceed without actuator creation")
            sys.exit(1)
        
        results.append(("Action Clamping", test_actuator_action_clamping()))
        results.append(("Trade Signal Generation", test_actuator_trade_signals()))
        results.append(("Zero Substrate Output", test_actuator_with_zero_substrate_output()))
        results.append(("Multiple Action Calls", test_actuator_multiple_actions()))
        results.append(("Actuator Reset", test_actuator_reset()))
        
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
            print("ALL ACTUATOR TESTS PASSED ✓")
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

