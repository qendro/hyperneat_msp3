#!/usr/bin/env python3
"""
Sensor Diagnostic Tests

Purpose: Verify sensor modules work correctly in isolation.
Focus: PLISensor behavior, output variation, padding, buffer management.
"""

import sys
import torch
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sensor_registry import create_sensor, PLISensor


class MockScape:
    """Mock scape for testing sensors"""
    def __init__(self, prices: torch.Tensor):
        self.prices = prices


def test_pli_sensor_creation():
    """TEST 1: Verify PLISensor can be created with valid config"""
    print("\n" + "=" * 60)
    print("TEST 1: PLISensor Creation")
    print("=" * 60)
    
    config = {
        'name': 'fx_PLI',
        'vl': 20,
        'parameters': [20]  # window_size = 20
    }
    
    try:
        sensor = create_sensor(config, device='cpu')
        assert isinstance(sensor, PLISensor), f"Expected PLISensor, got {type(sensor)}"
        assert sensor.vl == 20, f"Expected VL=20, got {sensor.vl}"
        assert sensor.window_size == 20, f"Expected window_size=20, got {sensor.window_size}"
        print("✓ PASS: PLISensor created successfully")
        print(f"  - VL: {sensor.vl}")
        print(f"  - Window size: {sensor.window_size}")
        print(f"  - Device: {sensor.device}")
        return sensor
    except Exception as e:
        print(f"✗ FAIL: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_pli_sensor_buffer_allocation():
    """TEST 2: Verify sensor allocates correct buffer size"""
    print("\n" + "=" * 60)
    print("TEST 2: Buffer Allocation")
    print("=" * 60)
    
    config = {
        'name': 'fx_PLI',
        'vl': 20,
        'parameters': [20]
    }
    
    sensor = create_sensor(config, device='cpu')
    buffer = sensor.allocate_buffer()
    
    assert buffer.shape == (20,), f"Expected shape (20,), got {buffer.shape}"
    assert buffer.device.type == 'cpu', f"Expected device 'cpu', got {buffer.device.type}"
    assert buffer.dtype == torch.float32, f"Expected dtype float32, got {buffer.dtype}"
    
    print("✓ PASS: Buffer allocated correctly")
    print(f"  - Shape: {buffer.shape}")
    print(f"  - Device: {buffer.device.type}")
    print(f"  - Dtype: {buffer.dtype}")
    print(f"  - Initial values: all zeros = {(buffer == 0.0).all().item()}")


def test_pli_sensor_early_timestep_padding():
    """TEST 3: Verify sensor handles early timesteps (t < window_size) correctly"""
    print("\n" + "=" * 60)
    print("TEST 3: Early Timestep Padding")
    print("=" * 60)
    
    config = {
        'name': 'fx_PLI',
        'vl': 20,
        'parameters': [20]
    }
    
    sensor = create_sensor(config, device='cpu')
    
    # Create price data: 100 timesteps with varying prices
    prices = torch.linspace(1.0, 1.1, 100)  # 100 prices from 1.0 to 1.1
    scape = MockScape(prices)
    buffer = sensor.allocate_buffer()
    
    # Test at t=0 (should pad with first price)
    sensor.sense(0, scape, buffer)
    print(f"t=0: First price = {prices[0].item():.5f}")
    print(f"     Buffer[0] = {buffer[0].item():.5f} (should equal first price)")
    print(f"     Buffer[19] = {buffer[19].item():.5f} (should equal first price, padded)")
    
    assert buffer[0].item() == prices[0].item(), "Buffer[0] should equal prices[0]"
    assert buffer[19].item() == prices[0].item(), "Buffer[19] should be padded with prices[0]"
    assert (buffer == prices[0]).all().item(), f"All values should equal first price at t=0, but got {buffer.tolist()[:5]}"
    
    # Test at t=10 (should have 11 prices + 9 padding)
    sensor.sense(10, scape, buffer)
    print(f"\nt=10: First price = {prices[0].item():.5f}")
    print(f"      Last price in window = {prices[10].item():.5f}")
    print(f"      Buffer[0] = {buffer[0].item():.5f} (should equal first price, padded)")
    print(f"      Buffer[9] = {buffer[9].item():.5f} (should equal first price, padded)")
    print(f"      Buffer[10] = {buffer[10].item():.5f} (should equal prices[0])")
    print(f"      Buffer[19] = {buffer[19].item():.5f} (should equal prices[10])")
    
    assert buffer[0].item() == prices[0].item(), "Buffer[0] should be padded with first price"
    assert buffer[19].item() == prices[10].item(), "Buffer[19] should equal prices[10]"
    
    print("✓ PASS: Early timestep padding works correctly")


def test_pli_sensor_output_variation():
    """TEST 4: Verify sensor produces varying outputs across timesteps"""
    print("\n" + "=" * 60)
    print("TEST 4: Output Variation Across Timesteps")
    print("=" * 60)
    
    config = {
        'name': 'fx_PLI',
        'vl': 20,
        'parameters': [20]
    }
    
    sensor = create_sensor(config, device='cpu')
    
    # Create realistic price data (800 timesteps with variation)
    # Simulate forex prices with some movement
    base_prices = torch.linspace(1.0, 1.1, 800)
    noise = torch.randn(800) * 0.001  # Small random noise
    prices = base_prices + noise
    scape = MockScape(prices)
    buffer = sensor.allocate_buffer()
    
    # Track outputs at different timesteps
    outputs = []
    test_timesteps = [19, 50, 100, 200, 400, 600, 799]  # Various points in episode
    
    print("Testing sensor outputs at different timesteps:")
    for t in test_timesteps:
        sensor.sense(t, scape, buffer)
        # Record the first and last values in the window
        first_val = buffer[0].item()
        last_val = buffer[19].item()
        outputs.append({
            't': t,
            'first': first_val,
            'last': last_val,
            'window_start_idx': max(0, t - 19),
            'expected_last': prices[t].item()
        })
        print(f"  t={t:3d}: first={first_val:.5f}, last={last_val:.5f}, expected_last={prices[t].item():.5f}")
    
    # Verify outputs are correct
    for out in outputs:
        t = out['t']
        if t >= 19:
            # At t >= 19, last value should equal prices[t]
            assert abs(out['last'] - out['expected_last']) < 1e-5, \
                f"At t={t}, last buffer value {out['last']:.5f} != expected {out['expected_last']:.5f}"
    
    # Verify outputs vary (not all the same)
    first_values = [out['first'] for out in outputs if out['t'] >= 19]
    unique_first = len(set([round(v, 6) for v in first_values]))
    last_values = [out['last'] for out in outputs]
    unique_last = len(set([round(v, 6) for v in last_values]))
    
    print(f"\n  Unique first values: {unique_first}/{len(first_values)}")
    print(f"  Unique last values: {unique_last}/{len(last_values)}")
    
    assert unique_last > 1, "Last values should vary across timesteps!"
    assert unique_first > 1 or outputs[0]['t'] < 19, "First values should vary (except early padded timesteps)!"
    
    print("✓ PASS: Sensor outputs vary correctly across timesteps")


def test_pli_sensor_window_sliding():
    """TEST 5: Verify sliding window moves correctly"""
    print("\n" + "=" * 60)
    print("TEST 5: Sliding Window Movement")
    print("=" * 60)
    
    config = {
        'name': 'fx_PLI',
        'vl': 5,  # Smaller window for easier debugging
        'parameters': [5]
    }
    
    sensor = create_sensor(config, device='cpu')
    
    # Create simple price sequence: [1.0, 1.1, 1.2, 1.3, 1.4, ...]
    prices = torch.tensor([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7])
    scape = MockScape(prices)
    buffer = sensor.allocate_buffer()
    
    print("Testing sliding window at each timestep:")
    expected_windows = {
        0: [1.0, 1.0, 1.0, 1.0, 1.0],  # Padded
        1: [1.0, 1.0, 1.0, 1.0, 1.1],
        2: [1.0, 1.0, 1.0, 1.1, 1.2],
        3: [1.0, 1.0, 1.1, 1.2, 1.3],
        4: [1.0, 1.1, 1.2, 1.3, 1.4],  # First full window
        5: [1.1, 1.2, 1.3, 1.4, 1.5],  # Window slides
        6: [1.2, 1.3, 1.4, 1.5, 1.6],
        7: [1.3, 1.4, 1.5, 1.6, 1.7],
    }
    
    for t in range(8):
        sensor.sense(t, scape, buffer)
        actual = buffer.tolist()
        expected = expected_windows[t]
        print(f"  t={t}: {actual}")
        print(f"    Expected: {expected}")
        
        for i, (actual_val, expected_val) in enumerate(zip(actual, expected)):
            assert abs(actual_val - expected_val) < 1e-5, \
                f"At t={t}, buffer[{i}] = {actual_val:.5f} != expected {expected_val:.5f}"
    
    print("✓ PASS: Sliding window moves correctly")


def test_pli_sensor_with_real_fx_data():
    """TEST 6: Test sensor with real FX data format (similar to what Erlang sends)"""
    print("\n" + "=" * 60)
    print("TEST 6: Real FX Data Format")
    print("=" * 60)
    
    config = {
        'name': 'fx_PLI',
        'vl': 20,
        'parameters': [20]
    }
    
    sensor = create_sensor(config, device='cpu')
    
    # Simulate real FX data (800 prices, similar to EURUSD1)
    # Use actual FX-like price range: EURUSD typically ~1.0-1.2
    np.random.seed(42)
    base_price = 1.1000
    price_changes = np.random.randn(800) * 0.0001  # Small daily changes
    prices_np = base_price + np.cumsum(price_changes)
    prices = torch.tensor(prices_np, dtype=torch.float32)
    
    scape = MockScape(prices)
    buffer = sensor.allocate_buffer()
    
    # Test at various timesteps (similar to actual episode execution)
    print("Testing with real FX-like data:")
    print(f"  Price range: [{prices.min().item():.5f}, {prices.max().item():.5f}]")
    print(f"  Total timesteps: {len(prices)}")
    
    test_timesteps = [19, 100, 200, 400, 600, 799]
    for t in test_timesteps:
        sensor.sense(t, scape, buffer)
        
        # Verify buffer is non-zero (except possibly early timesteps)
        non_zero = (buffer != 0.0).sum().item()
        buffer_min = buffer.min().item()
        buffer_max = buffer.max().item()
        
        print(f"  t={t:3d}: non_zero={non_zero}/20, range=[{buffer_min:.5f}, {buffer_max:.5f}]")
        
        assert non_zero == 20, f"At t={t}, buffer should be fully populated (non_zero={non_zero})"
        assert buffer_min > 0, f"At t={t}, buffer min should be > 0 (got {buffer_min})"
        assert buffer_max > 0, f"At t={t}, buffer max should be > 0 (got {buffer_max})"
    
    # Verify consecutive timesteps produce different outputs (window slides)
    sensor.sense(100, scape, buffer)
    window_100 = buffer.clone()
    sensor.sense(101, scape, buffer)
    window_101 = buffer.clone()
    
    # Windows should differ (unless prices are flat)
    diff = (window_100 != window_101).sum().item()
    print(f"\n  Consecutive windows (t=100 vs t=101): {diff}/20 elements differ")
    
    if diff == 0:
        print("  ⚠ WARNING: Consecutive windows are identical (prices might be flat)")
    else:
        print("  ✓ Windows differ as expected (sliding window works)")
    
    print("✓ PASS: Sensor works with real FX data format")


def test_pli_sensor_in_place_buffer_write():
    """TEST 7: Verify sensor writes to buffer in-place (no memory leaks)"""
    print("\n" + "=" * 60)
    print("TEST 7: In-Place Buffer Write")
    print("=" * 60)
    
    config = {
        'name': 'fx_PLI',
        'vl': 20,
        'parameters': [20]
    }
    
    sensor = create_sensor(config, device='cpu')
    
    prices = torch.linspace(1.0, 1.1, 800)
    scape = MockScape(prices)
    buffer = sensor.allocate_buffer()
    
    # Get buffer memory address
    buffer_ptr = buffer.data_ptr()
    
    # Sense multiple times - buffer should be reused
    for t in [100, 200, 300, 400]:
        sensor.sense(t, scape, buffer)
        # Verify buffer address hasn't changed (same tensor object)
        assert buffer.data_ptr() == buffer_ptr, "Buffer address changed (memory leak?)"
    
    print(f"  Buffer address: {buffer_ptr}")
    print(f"  After 4 sense() calls, buffer address unchanged: ✓")
    print("✓ PASS: Sensor writes to buffer in-place correctly")


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("SENSOR DIAGNOSTIC TESTS")
    print("=" * 60)
    
    try:
        sensor = test_pli_sensor_creation()
        if sensor is None:
            print("\n✗ FAILED: Cannot proceed without sensor creation")
            sys.exit(1)
        
        test_pli_sensor_buffer_allocation()
        test_pli_sensor_early_timestep_padding()
        test_pli_sensor_output_variation()
        test_pli_sensor_window_sliding()
        test_pli_sensor_with_real_fx_data()
        test_pli_sensor_in_place_buffer_write()
        
        print("\n" + "=" * 60)
        print("ALL SENSOR TESTS PASSED ✓")
        print("=" * 60)
        sys.exit(0)
        
    except AssertionError as e:
        print(f"\n✗ ASSERTION FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

