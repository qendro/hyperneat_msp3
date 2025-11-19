#!/usr/bin/env python3
"""
batched_scape.py - GPU-Native Batched FX Trading Simulation

Purpose: Batched trading simulation with sequential GPU processing.
All state maintained as [batch_size] GPU tensors, no CPU calls during execution.

Responsibilities:
- Maintain trading state for multiple agents simultaneously
- Process timesteps sequentially but entirely on GPU
- Compute fitness for all agents in batch
"""

import torch
from typing import Any


class BatchedFXScape:
    """
    GPU-native scape that maintains state as [batch_size] tensors.
    Updates state sequentially per timestep, but entirely on GPU.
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
        self.leverage = 50.0
        self.buy_money = 100.0
        self.spread = 0.000150
        self.initial_balance = 300.0
        
        # State tensors: [batch_size] - one per agent
        self.position = torch.zeros(batch_size, device=device, dtype=torch.int32)
        self.entry_price = torch.zeros(batch_size, device=device, dtype=torch.float32)
        self.prev_pc = torch.zeros(batch_size, device=device, dtype=torch.float32)
        self.balance = torch.full((batch_size,), self.initial_balance, device=device, dtype=torch.float32)
        self.realized_pnl = torch.zeros(batch_size, device=device, dtype=torch.float32)
        self.units = torch.zeros(batch_size, device=device, dtype=torch.int32)
    
    def reset(self):
        """Reset state for new episode (all on GPU)."""
        self.position.zero_()
        self.entry_price.zero_()
        self.prev_pc.zero_()
        self.balance.fill_(self.initial_balance)
        self.realized_pnl.zero_()
        self.units.zero_()
        self.current_timestep = 0
    
    def step_batch(self, actions: torch.Tensor, t: int):
        """
        Update state for one timestep (all on GPU).
        
        Args:
            actions: [batch_size] tensor of trading signals (continuous, after tanh)
            t: current timestep
        """
        self.current_timestep = t
        
        # Get current price (scalar tensor)
        current_price = self.prices[t]
        
        # Vectorized trading logic (all on GPU)
        self._update_trading_state(actions, current_price, t)
    
    def _update_trading_state(self, actions: torch.Tensor, price: torch.Tensor, t: int):
        """
        Update trading state for all agents in batch (GPU operations only).
        
        Args:
            actions: [batch_size] tensor of trading signals
            price: scalar current price
            t: current timestep
        """
        # Convert continuous actions to trinary (vectorized, matching Erlang functions:trinary/1)
        # Erlang: if (Val < 0.33) and (Val > -0.33) -> 0; Val >= 0.33 -> 1; Val =< -0.33 -> -1
        trinary_actions = torch.where(
            actions >= 0.33,
            torch.ones_like(actions, dtype=torch.int32),  # BUY
            torch.where(
                actions <= -0.33,
                -torch.ones_like(actions, dtype=torch.int32),  # SELL
                torch.zeros_like(actions, dtype=torch.int32)  # HOLD
            )
        )
        
        # Vectorized position updates (all on GPU)
        # Logic: if position != action and action != 0, close and reverse
        should_close = (self.position != 0) & (trinary_actions == 0)
        should_reverse = (self.position != trinary_actions) & (trinary_actions != 0)
        
        # Close positions
        self._close_positions(should_close, price)
        
        # Open/reverse positions
        should_open = (self.position == 0) & (trinary_actions != 0)
        self._open_positions(should_open | should_reverse, trinary_actions, price)
        
        # Update previous percentage change (vectorized, all on GPU)
        if t > 0:
            prev_price = self.prices[t - 1]
            # Calculate price change (scalar, same for all agents)
            price_change_scalar = torch.where(
                prev_price > 0,
                (price - prev_price) / prev_price,
                torch.tensor(0.0, device=self.device, dtype=torch.float32)
            )
            # Fill all agents with same value (broadcasting)
            self.prev_pc.fill_(price_change_scalar.item())
    
    def _close_positions(self, mask: torch.Tensor, price: torch.Tensor):
        """
        Close positions for agents where mask is True (vectorized).
        
        Args:
            mask: [batch_size] boolean tensor (True = close position)
            price: Current market price (scalar tensor)
        """
        # Calculate unrealized P&L (all on GPU)
        change = price - self.entry_price
        profit = self.position.float() * change * self.units.float()
        
        # Update balance and realized P&L (only for agents in mask)
        self.balance = torch.where(mask, self.balance + profit, self.balance)
        self.realized_pnl = torch.where(mask, self.realized_pnl + profit, self.realized_pnl)
        
        # Clear position state
        self.position = torch.where(mask, torch.zeros_like(self.position), self.position)
        self.entry_price = torch.where(mask, torch.zeros_like(self.entry_price), self.entry_price)
        self.units = torch.where(mask, torch.zeros_like(self.units), self.units)
    
    def _open_positions(self, mask: torch.Tensor, directions: torch.Tensor, price: torch.Tensor):
        """
        Open positions for agents where mask is True (vectorized).
        
        Args:
            mask: [batch_size] boolean tensor (True = open position)
            directions: [batch_size] int32 tensor (1=long, -1=short)
            price: Current market price (scalar tensor)
        """
        # Calculate entry price with spread (Erlang: Entry = Quote + Spread*Action)
        entry = price + self.spread * directions.float()
        
        # Calculate units (Erlang: Units = round((BuyMoney*Leverage)/Entry))
        units = torch.round((self.buy_money * self.leverage) / entry).int()
        
        # Update position state (only for agents in mask)
        self.position = torch.where(mask, directions, self.position)
        self.entry_price = torch.where(mask, entry, self.entry_price)
        self.units = torch.where(mask, units, self.units)
    
    def get_fitness(self) -> torch.Tensor:
        """
        Get fitness for all agents (balance + unrealized P&L).
        
        Returns:
            [batch_size] tensor of fitness values (still on GPU)
        """
        # Calculate unrealized P&L at current timestep (all on GPU)
        current_price = self.prices[self.current_timestep]
        change = current_price - self.entry_price
        profit = self.position.float() * change * self.units.float()
        unrealized_pnl = profit
        
        # Fitness = balance + unrealized_pnl (all on GPU)
        fitness = self.balance + unrealized_pnl
        return fitness
    
    def get_unrealized_pnl(self) -> torch.Tensor:
        """Get current unrealized P&L for all agents."""
        current_price = self.prices[self.current_timestep]
        change = current_price - self.entry_price
        profit = self.position.float() * change * self.units.float()
        return profit
    
    def is_in_position(self) -> torch.Tensor:
        """Check which agents are in position."""
        return self.position != 0

