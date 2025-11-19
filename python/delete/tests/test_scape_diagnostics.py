#!/usr/bin/env python3
"""
Scape Diagnostic Tests

Purpose: Verify scape module works correctly in isolation.
Focus: Trade execution, P&L tracking, fitness calculation, position management.
"""

import sys
import torch
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scape import create_scape, FXScape
from spec_loader import ScapeConfig


def test_scape_creation():
    """TEST 1: Verify scape can be created with valid config"""
    print("\n" + "=" * 60)
    print("TEST 1: Scape Creation")
    print("=" * 60)
    
    # Create scape config
    prices = torch.tensor([1.0, 1.1, 1.2, 1.3, 1.4])
    config = ScapeConfig(
        type='fx_sim',
        prices=prices.numpy(),
        timesteps=5
    )
    
    try:
        scape = create_scape(config, device='cpu')
        assert isinstance(scape, FXScape), f"Expected FXScape, got {type(scape)}"
        assert scape.max_timesteps == 5, f"Expected timesteps=5, got {scape.max_timesteps}"
        assert len(scape.prices) == 5, f"Expected 5 prices, got {len(scape.prices)}"
        
        print("✓ PASS: Scape created successfully")
        print(f"  - Type: fx_sim")
        print(f"  - Timesteps: {scape.max_timesteps}")
        print(f"  - Prices: {len(scape.prices)} values")
        print(f"  - Price range: [{scape.prices.min():.2f}, {scape.prices.max():.2f}]")
        return scape
    except Exception as e:
        print(f"✗ FAIL: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_scape_reset():
    """TEST 2: Verify scape reset works correctly"""
    print("\n" + "=" * 60)
    print("TEST 2: Scape Reset")
    print("=" * 60)
    
    prices = torch.tensor([1.0, 1.1, 1.2, 1.3, 1.4])
    config = ScapeConfig(type='fx_sim', prices=prices.numpy(), timesteps=5)
    scape = create_scape(config, device='cpu')
    
    # Set some state
    scape.entry_price.fill_(1.0)
    scape.realized_pnl.fill_(0.5)
    scape.current_timestep = 3
    
    print(f"  Before reset: entry_price={scape.entry_price.item():.1f}, "
          f"realized_pnl={scape.realized_pnl.item():.1f}, timestep={scape.current_timestep}")
    
    # Reset
    scape.reset()
    
    print(f"  After reset: entry_price={scape.entry_price.item():.1f}, "
          f"realized_pnl={scape.realized_pnl.item():.1f}, timestep={scape.current_timestep}")
    
    assert scape.entry_price.item() == 0.0, f"Expected entry_price=0.0, got {scape.entry_price.item()}"
    assert scape.realized_pnl.item() == 0.0, f"Expected realized_pnl=0.0, got {scape.realized_pnl.item()}"
    assert scape.current_timestep == 0, f"Expected timestep=0, got {scape.current_timestep}"
    
    print("✓ PASS: Scape reset works correctly")
    return True


def test_scape_buy_signal():
    """TEST 3: Verify scape executes buy signals correctly"""
    print("\n" + "=" * 60)
    print("TEST 3: Buy Signal Execution")
    print("=" * 60)
    
    prices = torch.tensor([1.0, 1.1, 1.2, 1.3, 1.4])
    config = ScapeConfig(type='fx_sim', prices=prices.numpy(), timesteps=5)
    scape = create_scape(config, device='cpu')
    
    # Buy signal (action > 0.5) at t=0
    scape.step(0.8, 0)
    
    print(f"  Action=0.8 (BUY) at t=0, price={prices[0].item():.1f}")
    print(f"  Entry price: {scape.entry_price.item():.1f}")
    print(f"  In position: {scape.is_in_position()}")
    
    assert scape.is_in_position(), "Should be in position after buy signal"
    assert scape.entry_price.item() == 1.0, f"Expected entry_price=1.0, got {scape.entry_price.item()}"
    assert scape.realized_pnl.item() == 0.0, f"Expected realized_pnl=0.0, got {scape.realized_pnl.item()}"
    
    print("✓ PASS: Buy signal executed correctly")
    return True


def test_scape_sell_signal():
    """TEST 4: Verify scape executes sell signals correctly"""
    print("\n" + "=" * 60)
    print("TEST 4: Sell Signal Execution")
    print("=" * 60)
    
    prices = torch.tensor([1.0, 1.1, 1.2, 1.3, 1.4])
    config = ScapeConfig(type='fx_sim', prices=prices.numpy(), timesteps=5)
    scape = create_scape(config, device='cpu')
    
    # Buy at t=0 (price=1.0)
    scape.step(0.8, 0)
    print(f"  Bought at t=0, price={prices[0].item():.1f}, entry={scape.entry_price.item():.1f}")
    
    # Sell at t=2 (price=1.2)
    scape.step(-0.8, 2)
    
    print(f"  Action=-0.8 (SELL) at t=2, price={prices[2].item():.1f}")
    print(f"  Entry price: {scape.entry_price.item():.1f}")
    print(f"  Realized P&L: {scape.realized_pnl.item():.1f}")
    print(f"  In position: {scape.is_in_position()}")
    
    assert not scape.is_in_position(), "Should not be in position after sell"
    assert scape.entry_price.item() == 0.0, f"Expected entry_price=0.0, got {scape.entry_price.item()}"
    assert abs(scape.realized_pnl.item() - 0.2) < 1e-5, f"Expected realized_pnl=0.2, got {scape.realized_pnl.item()}"
    # P&L = sell_price - buy_price = 1.2 - 1.0 = 0.2
    
    print("✓ PASS: Sell signal executed correctly")
    return True


def test_scape_hold_signal():
    """TEST 5: Verify scape handles hold signals correctly"""
    print("\n" + "=" * 60)
    print("TEST 5: Hold Signal Handling")
    print("=" * 60)
    
    prices = torch.tensor([1.0, 1.1, 1.2, 1.3, 1.4])
    config = ScapeConfig(type='fx_sim', prices=prices.numpy(), timesteps=5)
    scape = create_scape(config, device='cpu')
    
    # Buy at t=0
    scape.step(0.8, 0)
    entry_before = scape.entry_price.item()
    pnl_before = scape.realized_pnl.item()
    
    print(f"  Bought at t=0, entry={entry_before:.1f}, pnl={pnl_before:.1f}")
    
    # Hold at t=1 (action between -0.5 and 0.5)
    scape.step(0.0, 1)  # Hold signal
    entry_after = scape.entry_price.item()
    pnl_after = scape.realized_pnl.item()
    
    print(f"  Action=0.0 (HOLD) at t=1, price={prices[1].item():.1f}")
    print(f"  Entry price: {entry_after:.1f} (should be unchanged)")
    print(f"  Realized P&L: {pnl_after:.1f} (should be unchanged)")
    
    assert scape.is_in_position(), "Should still be in position after hold"
    assert entry_after == entry_before, f"Entry price should be unchanged, got {entry_after}"
    assert pnl_after == pnl_before, f"Realized P&L should be unchanged, got {pnl_after}"
    
    # Test hold when flat
    scape.step(-0.8, 2)  # Close position
    scape.step(0.3, 3)  # Hold when flat
    
    print(f"  Closed position at t=2, now flat")
    print(f"  Action=0.3 (HOLD) at t=3, entry={scape.entry_price.item():.1f}")
    
    assert not scape.is_in_position(), "Should remain flat after hold"
    assert scape.entry_price.item() == 0.0, f"Expected entry_price=0.0, got {scape.entry_price.item()}"
    
    print("✓ PASS: Hold signal handled correctly")
    return True


def test_scape_fitness_calculation():
    """TEST 6: Verify scape calculates fitness correctly"""
    print("\n" + "=" * 60)
    print("TEST 6: Fitness Calculation")
    print("=" * 60)
    
    prices = torch.tensor([1.0, 1.1, 1.2, 1.3, 1.4])
    config = ScapeConfig(type='fx_sim', prices=prices.numpy(), timesteps=5)
    scape = create_scape(config, device='cpu')
    
    # Scenario: Buy at t=0 (1.0), sell at t=2 (1.2), buy at t=3 (1.3), sell at t=4 (1.4)
    # Expected P&L: (1.2 - 1.0) + (1.4 - 1.3) = 0.2 + 0.1 = 0.3
    
    print("Executing trade sequence:")
    scape.step(0.8, 0)  # Buy at 1.0
    print(f"  t=0: BUY at {prices[0].item():.1f}, entry={scape.entry_price.item():.1f}, pnl={scape.realized_pnl.item():.1f}")
    
    scape.step(0.3, 1)  # Hold
    print(f"  t=1: HOLD at {prices[1].item():.1f}, pnl={scape.realized_pnl.item():.1f}")
    
    scape.step(-0.8, 2)  # Sell at 1.2
    print(f"  t=2: SELL at {prices[2].item():.1f}, entry={scape.entry_price.item():.1f}, pnl={scape.realized_pnl.item():.1f}")
    
    scape.step(0.8, 3)  # Buy at 1.3
    print(f"  t=3: BUY at {prices[3].item():.1f}, entry={scape.entry_price.item():.1f}, pnl={scape.realized_pnl.item():.1f}")
    
    scape.step(-0.8, 4)  # Sell at 1.4
    print(f"  t=4: SELL at {prices[4].item():.1f}, entry={scape.entry_price.item():.1f}, pnl={scape.realized_pnl.item():.1f}")
    
    fitness = scape.get_fitness()
    expected_fitness = (1.2 - 1.0) + (1.4 - 1.3)  # 0.2 + 0.1 = 0.3
    
    print(f"\n  Final fitness: {fitness:.3f}")
    print(f"  Expected fitness: {expected_fitness:.3f}")
    
    assert abs(fitness - expected_fitness) < 1e-5, \
        f"Expected fitness={expected_fitness:.3f}, got {fitness:.3f}"
    
    print("✓ PASS: Fitness calculated correctly")
    return True


def test_scape_multiple_trades():
    """TEST 7: Verify scape handles multiple trades correctly"""
    print("\n" + "=" * 60)
    print("TEST 7: Multiple Trades")
    print("=" * 60)
    
    prices = torch.tensor([1.0, 1.05, 1.1, 1.08, 1.15, 1.12, 1.2])
    config = ScapeConfig(type='fx_sim', prices=prices.numpy(), timesteps=7)
    scape = create_scape(config, device='cpu')
    
    # Execute multiple trades
    trades = [
        (0, 0.8, "BUY", 1.0),   # Buy at 1.0
        (2, -0.8, "SELL", 1.1), # Sell at 1.1 (profit +0.1)
        (3, 0.8, "BUY", 1.08),  # Buy at 1.08
        (4, -0.8, "SELL", 1.15), # Sell at 1.15 (profit +0.07)
        (5, 0.8, "BUY", 1.12),  # Buy at 1.12
        (6, -0.8, "SELL", 1.2),  # Sell at 1.2 (profit +0.08)
    ]
    
    print("Executing multiple trades:")
    for t, action, signal, price in trades:
        scape.step(action, t)
        print(f"  t={t}: {signal:4s} at {price:.2f}, "
              f"entry={scape.entry_price.item():.3f}, "
              f"realized_pnl={scape.realized_pnl.item():.3f}")
    
    fitness = scape.get_fitness()
    expected_fitness = (1.1 - 1.0) + (1.15 - 1.08) + (1.2 - 1.12)  # 0.1 + 0.07 + 0.08 = 0.25
    
    print(f"\n  Final fitness: {fitness:.3f}")
    print(f"  Expected fitness: {expected_fitness:.3f}")
    
    assert abs(fitness - expected_fitness) < 1e-5, \
        f"Expected fitness={expected_fitness:.3f}, got {fitness:.3f}"
    
    print("✓ PASS: Multiple trades handled correctly")
    return True


def test_scape_no_trades_zero_fitness():
    """TEST 8: Verify scape returns zero fitness when no trades executed"""
    print("\n" + "=" * 60)
    print("TEST 8: Zero Fitness (No Trades)")
    print("=" * 60)
    
    prices = torch.tensor([1.0, 1.1, 1.2, 1.3, 1.4])
    config = ScapeConfig(type='fx_sim', prices=prices.numpy(), timesteps=5)
    scape = create_scape(config, device='cpu')
    
    # Hold throughout entire episode (no trades)
    for t in range(5):
        scape.step(0.0, t)  # Hold signal
    
    fitness = scape.get_fitness()
    
    print(f"  Actions: all HOLD (0.0)")
    print(f"  Final fitness: {fitness:.3f}")
    print(f"  Realized P&L: {scape.realized_pnl.item():.3f}")
    
    assert fitness == 0.0, f"Expected fitness=0.0 with no trades, got {fitness:.3f}"
    assert scape.realized_pnl.item() == 0.0, f"Expected realized_pnl=0.0, got {scape.realized_pnl.item()}"
    
    print("✓ PASS: Zero fitness returned when no trades executed")
    print("  ⚠ This matches the log scenario - zero actions → no trades → zero fitness")
    return True


def test_scape_unrealized_pnl():
    """TEST 9: Verify unrealized P&L calculation"""
    print("\n" + "=" * 60)
    print("TEST 9: Unrealized P&L")
    print("=" * 60)
    
    prices = torch.tensor([1.0, 1.1, 1.2, 1.3, 1.4])
    config = ScapeConfig(type='fx_sim', prices=prices.numpy(), timesteps=5)
    scape = create_scape(config, device='cpu')
    
    # Buy at t=0 (price=1.0)
    scape.step(0.8, 0)
    
    # Check unrealized P&L at different timesteps
    print("Checking unrealized P&L while in position:")
    for t in range(1, 5):
        scape.step(0.0, t)  # Hold
        unrealized = scape.get_unrealized_pnl()
        expected = prices[t].item() - prices[0].item()
        
        print(f"  t={t}: price={prices[t].item():.1f}, "
              f"unrealized={unrealized:.3f}, expected={expected:.3f}")
        
        assert abs(unrealized - expected) < 1e-5, \
            f"At t={t}, expected unrealized={expected:.3f}, got {unrealized:.3f}"
    
    # Close position
    scape.step(-0.8, 4)
    unrealized_after = scape.get_unrealized_pnl()
    
    print(f"  After closing: unrealized={unrealized_after:.3f} (should be 0)")
    assert unrealized_after == 0.0, f"Expected unrealized=0.0 after closing, got {unrealized_after:.3f}"
    
    print("✓ PASS: Unrealized P&L calculated correctly")
    return True


def test_scape_buy_when_already_in_position():
    """TEST 10: Verify scape ignores buy signals when already in position"""
    print("\n" + "=" * 60)
    print("TEST 10: Buy When Already In Position")
    print("=" * 60)
    
    prices = torch.tensor([1.0, 1.1, 1.2, 1.3])
    config = ScapeConfig(type='fx_sim', prices=prices.numpy(), timesteps=4)
    scape = create_scape(config, device='cpu')
    
    # Buy at t=0 (price=1.0)
    scape.step(0.8, 0)
    entry_initial = scape.entry_price.item()
    
    print(f"  Bought at t=0, entry={entry_initial:.1f}")
    
    # Try to buy again at t=1 (should be ignored - already in position)
    scape.step(0.8, 1)
    entry_after = scape.entry_price.item()
    
    print(f"  Buy signal at t=1, price={prices[1].item():.1f} (should be ignored)")
    print(f"  Entry price: {entry_after:.1f} (should be unchanged)")
    
    assert scape.entry_price.item() == entry_initial, \
        f"Entry price should remain {entry_initial:.1f}, got {entry_after:.1f}"
    assert scape.is_in_position(), "Should still be in position"
    
    print("✓ PASS: Buy signal ignored when already in position")
    return True


def test_scape_sell_when_flat():
    """TEST 11: Verify scape ignores sell signals when flat"""
    print("\n" + "=" * 60)
    print("TEST 11: Sell When Flat")
    print("=" * 60)
    
    prices = torch.tensor([1.0, 1.1, 1.2])
    config = ScapeConfig(type='fx_sim', prices=prices.numpy(), timesteps=3)
    scape = create_scape(config, device='cpu')
    
    # Try to sell when flat (should be ignored)
    scape.step(-0.8, 0)
    
    print(f"  Sell signal at t=0 when flat (should be ignored)")
    print(f"  Entry price: {scape.entry_price.item():.1f}")
    print(f"  Realized P&L: {scape.realized_pnl.item():.1f}")
    
    assert not scape.is_in_position(), "Should remain flat"
    assert scape.entry_price.item() == 0.0, f"Expected entry_price=0.0, got {scape.entry_price.item()}"
    assert scape.realized_pnl.item() == 0.0, f"Expected realized_pnl=0.0, got {scape.realized_pnl.item()}"
    
    print("✓ PASS: Sell signal ignored when flat")
    return True


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("SCAPE DIAGNOSTIC TESTS")
    print("=" * 60)
    
    results = []
    
    try:
        scape = test_scape_creation()
        if scape is None:
            print("\n✗ FAILED: Cannot proceed without scape creation")
            sys.exit(1)
        
        results.append(("Scape Reset", test_scape_reset()))
        results.append(("Buy Signal", test_scape_buy_signal()))
        results.append(("Sell Signal", test_scape_sell_signal()))
        results.append(("Hold Signal", test_scape_hold_signal()))
        results.append(("Fitness Calculation", test_scape_fitness_calculation()))
        results.append(("Multiple Trades", test_scape_multiple_trades()))
        results.append(("Zero Fitness (No Trades)", test_scape_no_trades_zero_fitness()))
        results.append(("Unrealized P&L", test_scape_unrealized_pnl()))
        results.append(("Buy When In Position", test_scape_buy_when_already_in_position()))
        results.append(("Sell When Flat", test_scape_sell_when_flat()))
        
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
            print("ALL SCAPE TESTS PASSED ✓")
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

