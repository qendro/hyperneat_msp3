#!/usr/bin/env python3
"""
batched_scape.py - GPU-Native Batched FX Trading Simulation State

Purpose: Maintain trading state for batched agents.
State is maintained as [batch_size] GPU tensors and updated by FusedEpisodeLoop.

Responsibilities:
- Maintain trading state for multiple agents simultaneously
- Provide state tensors to FusedEpisodeLoop for scripted execution
- Compute fitness for all agents in batch
"""

import torch
from typing import Any


class BatchedFXScape:
    """
    GPU-native scape that maintains state as [batch_size] tensors.
    State is updated by FusedEpisodeLoop (scripted fast path).
    """
    
    def __init__(self, batch_size: int, timesteps: int, prices: torch.Tensor, device: str = 'mps'):
        """
        Initialize batched FX scape.
        
        Args:
            batch_size: Number of agents in batch
            timesteps: Number of timesteps in episode
            prices: [timesteps] GPU tensor of prices
            device: Target device ('mps', 'cuda', 'cpu')
        """
        self.batch_size = batch_size
        self.device = device
        
        # Price data: [timesteps] on GPU
        if isinstance(prices, torch.Tensor):
            self.prices = prices.to(device)
        else:
            self.prices = torch.tensor(prices, device=device, dtype=torch.float32)
        
        self.max_timesteps = timesteps
        self.current_timestep = 0
        
        # Trading parameters (matching Erlang config.erl)
        # Hoist as device buffers for scripted code
        self.leverage = 50.0
        self.buy_money = 100.0
        self.spread = 0.000150
        self.initial_balance = 300.0
        
        # Note: Scratch buffers are allocated inside FusedEpisodeLoop, not here
        
        # State tensors: [batch_size] - one per agent
        self.position = torch.zeros(batch_size, device=device, dtype=torch.int32)
        self.entry_price = torch.zeros(batch_size, device=device, dtype=torch.float32)
        self.prev_pc = torch.zeros(batch_size, device=device, dtype=torch.float32)
        self.balance = torch.full((batch_size,), self.initial_balance, device=device, dtype=torch.float32)
        self.realized_pnl = torch.zeros(batch_size, device=device, dtype=torch.float32)
        self.units = torch.zeros(batch_size, device=device, dtype=torch.int32)
        
        # Halt/goal tracking: [batch_size] boolean tensors
        self.goal_flags = torch.zeros(batch_size, device=device, dtype=torch.bool)
    
    def reset(self):
        """Reset state for new episode (all on GPU)."""
        self.position.zero_()
        self.entry_price.zero_()
        self.prev_pc.zero_()
        self.balance.fill_(self.initial_balance)
        self.realized_pnl.zero_()
        self.units.zero_()
        self.current_timestep = 0
        self.goal_flags.zero_()
    
    def _calculate_unrealized_pnl(self, price: torch.Tensor) -> torch.Tensor:
        """
        Calculate unrealized P&L for all agents (all on GPU).
        
        Args:
            price: Current market price (scalar tensor)
        
        Returns:
            [batch_size] tensor of unrealized P&L
        """
        change = price - self.entry_price
        profit = self.position.float() * change * self.units.float()
        return profit
    
    def get_fitness_and_goals(self) -> tuple:
        """
        Get fitness and goal flags for all agents (balance + unrealized P&L).
        
        Returns:
            Tuple of ([batch_size] fitness tensor, [batch_size] goal flags tensor)
        """
        # Calculate unrealized P&L at current timestep (all on GPU)
        current_price = self.prices[self.current_timestep]
        unrealized_pnl = self._calculate_unrealized_pnl(current_price)
        
        # Fitness = balance + unrealized_pnl (all on GPU)
        fitness = self.balance + unrealized_pnl
        
        return fitness, self.goal_flags
    
