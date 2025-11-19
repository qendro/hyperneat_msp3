#!/usr/bin/env python3
"""
Basic unit tests for Phase 1A Python modules.

Tests spec loading, sensor creation, substrate execution, and full pipeline.
"""

import sys
import numpy as np
import torch
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from spec_loader import (
    SubstrateConfig, SensorConfig, ActuatorConfig, ConnectionSpec,
    TuningConfig, ScapeConfig, AgentSpec, build_agent_spec
)
from sensor_registry import create_sensor, PLISensor, PCISensor
from substrate import Substrate
from actuator import create_actuator, Actuator
from scape import create_scape, FXScape
from fused_agent import FusedAgent


def create_test_spec(densities=[20, 5, 1], timesteps=200):
    """Create a minimal test spec for unit testing"""
    
    # Sensor config
    sensor_config = SensorConfig(
        id=(1.0, 'sensor'),
        name='fx_PLI',
        type='fx',
        vl=20,
        parameters=[20],
        scape={},
        fanout_ids=[]
    )
    
    # Actuator config
    actuator_config = ActuatorConfig(
        id=(1.0, 'actuator'),
        name='fx_Trade',
        type='fx',
        vl=1,
        parameters=[],
        scape={},
        fanin_ids=[]
    )
    
    # Substrate config
    substrate_config = SubstrateConfig(
        id=(1.0, 'substrate'),
        densities=densities,
        linkform='l2l_feedforward',
        plasticity='none'
    )
    
    # Generate simple connection weights (all ones for testing)
    pairs = []
    for layer_idx in range(len(densities) - 1):
        from_dim = densities[layer_idx]
        to_dim = densities[layer_idx + 1]
        for to_idx in range(to_dim):
            for from_idx in range(from_dim):
                pairs.append({
                    'layers': (layer_idx, layer_idx + 1),
                    'from': from_idx,
                    'to': to_idx,
                    'weight': 0.1  # Small weights for stability
                })
    
    connections = ConnectionSpec(
        status='ready',
        total=len(pairs),
        pairs=pairs
    )
    
    # Tuning config (not used in Phase 1A)
    tuning = TuningConfig(
        max_attempts=200,
        tuning_selection_f=('all', None),
        tuning_duration_f=('wsize_proportional', 0.5),
        annealing_parameter=0.5,
        perturbation_range=0.5
    )
    
    # Scape config
    prices = np.random.randn(timesteps).cumsum() + 1.2000
    scape_data = ScapeConfig(
        type='fx_sim',
        prices=prices,
        timesteps=timesteps
    )
    
    # Agent spec
    spec = AgentSpec(
        spec_version='v1',
        agent_id=(1.0, 'test_agent'),
        generation=0,
        specie_id=1.0,
        opmode='gt',
        rng_seed=(0, 0, 0),
        substrate=substrate_config,
        sensors=[sensor_config],
        actuators=[actuator_config],
        neurons=[],  # Empty for testing
        connections=connections,
        tuning=tuning,
        scape_data=scape_data,
        ids={'sensors': [], 'actuators': [], 'neurons': [], 'cpp': [], 'cep': []}
    )
    
    return spec


class TestSensors:
    """Test sensor implementations"""
    
    def test_pli_sensor_creation(self):
        """Test PLI sensor can be created"""
        config = {
            'name': 'fx_PLI',
            'vl': 20,
            'parameters': [20]
        }
        sensor = create_sensor(config, device='cpu')
        assert isinstance(sensor, PLISensor)
        assert sensor.vl == 20
        assert sensor.window_size == 20
    
    def test_pli_sensor_buffer(self):
        """Test PLI sensor buffer allocation"""
        config = {
            'name': 'fx_PLI',
            'vl': 20,
            'parameters': [20]
        }
        sensor = create_sensor(config, device='cpu')
        buffer = sensor.allocate_buffer()
        assert buffer.shape == (20,)
        assert buffer.device.type == 'cpu'
    
    def test_pli_sensor_sense(self):
        """Test PLI sensor observation generation"""
        config = {
            'name': 'fx_PLI',
            'vl': 20,
            'parameters': [20]
        }
        sensor = create_sensor(config, device='cpu')
        buffer = sensor.allocate_buffer()
        
        # Create mock scape with prices
        prices = torch.randn(100)
        
        class MockScape:
            def __init__(self):
                self.prices = prices
        
        scape = MockScape()
        
        # Sense at timestep 50
        sensor.sense(50, scape, buffer)
        
        # Should have last 20 prices
        assert buffer.shape == (20,)
        assert not torch.isnan(buffer).any()
    
    def test_pci_sensor_creation(self):
        """Test PCI sensor can be created"""
        config = {
            'name': 'fx_PCI',
            'vl': 80,
            'parameters': [10, 8]
        }
        sensor = create_sensor(config, device='cpu')
        assert isinstance(sensor, PCISensor)
        assert sensor.vl == 80
        assert sensor.h_res == 10
        assert sensor.v_res == 8


class TestSubstrate:
    """Test substrate forward pass (pure compute)"""
    
    def test_substrate_creation(self):
        """Test substrate can be created with explicit layer sizes"""
        # Create connection spec for testing
        pairs = []
        for layer_idx in range(2):  # 2 layers: [20, 5, 1]
            from_dim = [20, 5][layer_idx]
            to_dim = [5, 1][layer_idx]
            for to_idx in range(to_dim):
                for from_idx in range(from_dim):
                    pairs.append({
                        'layers': (layer_idx, layer_idx + 1),
                        'from': from_idx,
                        'to': to_idx,
                        'weight': 0.1
                    })
        
        from spec_loader import ConnectionSpec
        connections = ConnectionSpec(
            status='ready',
            total=len(pairs),
            pairs=pairs
        )
        
        # Create substrate with explicit layer sizes (Phase 1C: pure compute)
        substrate = Substrate(
            layer_sizes=[20, 5, 1],
            connections=connections,
            activation='tanh',
            device='cpu'
        )
        
        assert isinstance(substrate, Substrate)
        assert substrate.layer_sizes == [20, 5, 1]
        assert substrate.num_layers == 3
    
    def test_substrate_forward(self):
        """Test substrate forward pass executes"""
        # Create connection spec for testing
        pairs = []
        for layer_idx in range(2):  # 2 layers: [20, 5, 1]
            from_dim = [20, 5][layer_idx]
            to_dim = [5, 1][layer_idx]
            for to_idx in range(to_dim):
                for from_idx in range(from_dim):
                    pairs.append({
                        'layers': (layer_idx, layer_idx + 1),
                        'from': from_idx,
                        'to': to_idx,
                        'weight': 0.1
                    })
        
        from spec_loader import ConnectionSpec
        connections = ConnectionSpec(
            status='ready',
            total=len(pairs),
            pairs=pairs
        )
        
        # Create substrate with explicit layer sizes
        substrate = Substrate(
            layer_sizes=[20, 5, 1],
            connections=connections,
            activation='tanh',
            device='cpu'
        )
        
        # Create input
        input_tensor = torch.randn(20)
        
        # Forward pass
        output = substrate.forward(input_tensor)
        
        # Should produce output matching last layer dimension
        assert output.shape == (1,)
        assert not torch.isnan(output).any()


class TestActuator:
    """Test actuator implementations"""
    
    def test_actuator_creation(self):
        """Test actuator can be created"""
        config = {
            'name': 'fx_Trade',
            'vl': 1,
            'parameters': []
        }
        actuator = create_actuator(config, device='cpu')
        assert isinstance(actuator, Actuator)
        assert actuator.vl == 1
    
    def test_actuator_act(self):
        """Test actuator action generation"""
        config = {
            'name': 'fx_Trade',
            'vl': 1,
            'parameters': []
        }
        actuator = create_actuator(config, device='cpu')
        
        # Generate action from substrate output
        substrate_output = torch.tensor([0.5])
        actuator.act(substrate_output)
        
        # Check action is in valid range
        action = actuator.get_action_scalar()
        assert -1.0 <= action <= 1.0


class TestScape:
    """Test FX scape simulation"""
    
    def test_scape_creation(self):
        """Test scape can be created"""
        spec = create_test_spec()
        scape = create_scape(spec.scape_data, device='cpu')
        assert isinstance(scape, FXScape)
        assert scape.max_timesteps == 200
    
    def test_scape_reset(self):
        """Test scape reset"""
        spec = create_test_spec()
        scape = create_scape(spec.scape_data, device='cpu')
        
        # Modify state
        scape.entry_price.fill_(1.2000)
        scape.realized_pnl.fill_(100.0)
        
        # Reset
        scape.reset()
        
        # Should be back to zero
        assert scape.entry_price.item() == 0.0
        assert scape.realized_pnl.item() == 0.0
    
    def test_scape_trade_logic(self):
        """Test scape trade execution logic"""
        spec = create_test_spec()
        scape = create_scape(spec.scape_data, device='cpu')
        scape.reset()
        
        # Buy signal at t=0 (price ~ 1.2000)
        scape.step(0.8, 0)  # action > 0.5 = buy
        assert scape.is_in_position()
        entry = scape.entry_price.item()
        assert entry > 0
        
        # Sell signal at t=10 (price changed)
        scape.step(-0.8, 10)  # action < -0.5 = sell
        assert not scape.is_in_position()
        
        # Should have realized P&L
        pnl = scape.get_fitness()
        # P&L could be positive or negative depending on random prices
        assert isinstance(pnl, float)


class TestFusedAgent:
    """Test full agent execution pipeline (Phase 1C: FusedAgent)"""
    
    def test_fused_agent_creation(self):
        """Test FusedAgent can be created"""
        spec = create_test_spec()
        agent = FusedAgent(spec, device='cpu')
        assert agent.device == 'cpu'
        assert agent.layer_sizes == [20, 5, 1]
        assert len(agent.sensors) == 1
        assert len(agent.actuators) == 1
    
    def test_fused_agent_buffer_allocation(self):
        """Test FusedAgent buffer allocation (Phase 1C: buffers owned by FusedAgent)"""
        spec = create_test_spec()
        agent = FusedAgent(spec, device='cpu')
        
        # Check sensor buffer (obs_buffer)
        assert agent.obs_buffer.shape == (20,)  # Single sensor with vl=20
        assert agent.obs_buffer.device.type == 'cpu'
        
        # Check action buffer
        assert agent.action_buffer.shape == (1,)  # Single actuator with vl=1
        assert agent.action_buffer.device.type == 'cpu'
        
        # Check substrate layer buffers (owned by substrate)
        assert len(agent.substrate.layer_activations) == 3
        assert agent.substrate.layer_activations[0].shape == (20,)
        assert agent.substrate.layer_activations[1].shape == (5,)
        assert agent.substrate.layer_activations[2].shape == (1,)
    
    def test_fused_agent_single_timestep(self):
        """Test single timestep execution"""
        spec = create_test_spec(timesteps=10)  # Short episode
        agent = FusedAgent(spec, device='cpu')
        
        # Execute single timestep
        agent._execute_timestep(0)
        
        # Check components executed
        assert agent.scape.current_timestep == 0
    
    def test_fused_agent_full_episode(self):
        """Test full episode execution"""
        spec = create_test_spec(timesteps=50)  # Short episode for testing
        agent = FusedAgent(spec, device='cpu')
        
        # Run episode
        fitness = agent.execute_episode()
        
        # Should return a fitness value
        assert isinstance(fitness, float)
        
        # Fitness could be positive, negative, or zero
        # Just check it's a valid number
        assert not np.isnan(fitness)
    
    def test_fused_agent_layer_extraction(self):
        """Test FusedAgent extracts layer sizes correctly (Phase 1B: layer_structures)"""
        spec = create_test_spec()
        
        # Test with layer_structures (Phase 1B)
        if hasattr(spec.connections, 'layer_structures') and spec.connections.layer_structures:
            # Should use layer_structures if available
            agent = FusedAgent(spec, device='cpu')
            expected_sizes = [layer['neurode_count'] for layer in spec.connections.layer_structures]
            assert agent.layer_sizes == expected_sizes
        else:
            # Should fallback to sensor/actuator VL computation
            agent = FusedAgent(spec, device='cpu')
            assert agent.layer_sizes == [20, 5, 1]  # sensor=20, hidden=5, output=1


if __name__ == '__main__':
    # Run tests
    pytest.main([__file__, '-v', '-s'])

