#!/usr/bin/env python3
"""
scape.py - FX Simulation Environment

Purpose: Simulate forex trading environment with accumulator-based state tracking.

Responsibilities:
- Maintain persistent state (entry_price, realized_pnl) across timesteps
- Execute trades based on actuator signals
- Track P&L using accumulator pattern
- Provide fitness value at episode end
"""

import torch
import numpy as np
from typing import Any


class FXScape:
    """
    Forex trading simulator with minimal accumulator state.
    
    State Model:
        - entry_price: 0 = no position, >0 = price where long entered, <0 = price where short entered
        - realized_pnl: cumulative P&L from all closed trades
        - position: 0 = flat, 1 = long, -1 = short
    
    Trading Rules (matching Erlang fx:make_trade/3):
        - action == 0: Close any open position
        - action == 1: Enter/maintain long
        - action == -1: Enter/maintain short
        - If position != action and action != 0: close and reverse
    
    Fitness Calculation (matching Erlang fx profit model):
        - Fitness = balance + unrealized_PL at end of episode
        - Unrealized PL counts toward final fitness (open positions valued at last price)
    """
    
    def __init__(self, config: Any, device: str = 'mps'):
        """
        Initialize FX scape from configuration.
        
        Args:
            config: ScapeConfig with prices and timesteps
            device: Target device ('mps', 'cuda', 'cpu')
        """
        self.device = device
        
        # Load price data to device
        if isinstance(config.prices, torch.Tensor):
            self.prices = config.prices.to(device)
        else:
            self.prices = torch.tensor(config.prices, device=device, dtype=torch.float32)
        
        self.max_timesteps = config.timesteps
        
        # Trading parameters (matching Erlang config.erl)
        self.leverage = 50.0
        self.buy_money = 100.0
        self.spread = 0.000150
        self.initial_balance = 300.0
        
        # DIAGNOSTIC: Log price data variation
        import logging
        logger = logging.getLogger('gpu_runtime')
        if len(self.prices) > 0:
            price_min = self.prices.min().item()
            price_max = self.prices.max().item()
            price_mean = self.prices.mean().item()
            unique_prices = len(torch.unique(self.prices))
            logger.info(
                f"Scape prices loaded: len={len(self.prices)}, "
                f"unique={unique_prices}, "
                f"min={price_min:.6f}, max={price_max:.6f}, mean={price_mean:.6f}, "
                f"sample={[f'{p.item():.3f}' for p in self.prices[:5]]}"
            )
        
        # Persistent state (survives across all timesteps)
        # These tensors have stable addresses for CUDA graph compatibility
        self.entry_price = torch.tensor([0.0], device=device, dtype=torch.float32)
        self.realized_pnl = torch.tensor([0.0], device=device, dtype=torch.float32)
        self.balance = torch.tensor([self.initial_balance], device=device, dtype=torch.float32)
        self.unrealized_pnl = torch.tensor([0.0], device=device, dtype=torch.float32)
        self.position = torch.tensor([0], device=device, dtype=torch.int32)  # 0=flat, 1=long, -1=short
        self.units = torch.tensor([0], device=device, dtype=torch.int32)  # Number of units in position
        
        # Current timestep tracker
        self.current_timestep = 0
    
    def reset(self):
        """Reset state for new episode"""
        self.entry_price.fill_(0.0)
        self.realized_pnl.fill_(0.0)
        self.unrealized_pnl.fill_(0.0)
        self.balance.fill_(self.initial_balance)
        self.position.fill_(0)
        self.units.fill_(0)
        self.current_timestep = 0
    
    def step(self, action: float, t: int):
        """
        Execute one timestep of environment dynamics.
        
        Matches Erlang fx:make_trade/3 semantics:
        - Converts continuous action to trinary: -1, 0, 1
        - Action == 0: close any open position
        - Action == 1 or -1: open new position or hold if already in same direction
        - If switching direction (without 0): close and reverse
        
        Args:
            action: Trading signal from actuator (scalar, after tanh in [-1, 1])
            t: Current timestep index
        
        Side effects:
            Updates self.entry_price, self.realized_pnl, self.balance, self.position in-place
        """
        # Get current price and state
        current_price = self.prices[t].item()
        current_position = self.position.item()
        
        # Convert continuous action to trinary (matching Erlang functions:trinary/1)
        # Erlang: if (Val < 0.33) and (Val > -0.33) -> 0; Val >= 0.33 -> 1; Val =< -0.33 -> -1
        if -0.33 < action < 0.33:
            trinary_action = 0
        elif action >= 0.33:
            trinary_action = 1
        else:
            trinary_action = -1
        
        # DEBUG_DELETE: Log trinary conversion and trading decisions at sample timesteps
        if t < 5 or t % 100 == 0:
            import logging
            logger = logging.getLogger('gpu_runtime')
            logger.info(
                f"DEBUG_DELETE GPU_FX_SCAPE t={t}: raw_action={action:.6f}, "
                f"trinary_action={trinary_action}, current_position={current_position}, "
                f"entry_price={self.entry_price.item():.6f}, balance={self.balance.item():.2f}, "
                f"realized_pnl={self.realized_pnl.item():.2f}"
            )
        
        # Trading logic matching Erlang fx:make_trade/3
        if current_position == 0:
            # Flat: open position if action != 0
            if trinary_action == 0:
                pass  # stay flat
            else:
                self._open_order(current_price, trinary_action)
        else:
            # In position
            if trinary_action == 0:
                # Close position
                self._close_order(current_price, current_position)
            else:
                # Check if switching direction
                if current_position == trinary_action:
                    pass  # maintain position
                else:
                    # Close and reverse
                    self._close_order(current_price, current_position)
                    self._open_order(current_price, trinary_action)
        
        self.current_timestep = t
    
    def _open_order(self, price: float, direction: int):
        """
        Open a new position (matching Erlang open_order/3).
        
        Matches Erlang fx.erl lines 519-536:
        - Entry = Quote + Spread * Action
        - Units = round((BuyMoney * Leverage) / Entry)
        - Profit = Action * Change * Units
        - Unrealized_PL = Profit
        
        Args:
            price: Current market price (Quote)
            direction: 1 for long, -1 for short (Action)
        """
        # Calculate entry price with spread (Erlang: Entry = Quote + Spread*Action)
        entry = price + self.spread * direction
        
        # Calculate units (Erlang: Units = round((BuyMoney*Leverage)/Entry))
        units = int(round((self.buy_money * self.leverage) / entry))
        
        # Store position state
        self.entry_price.fill_(entry)
        self.position.fill_(direction)
        self.units.fill_(units)
        
        # Calculate initial unrealized P&L (should be negative due to spread)
        # Erlang: Change = Quote - Entry, Profit = Action*Change*Units
        change = price - entry
        profit = direction * change * units
        self.unrealized_pnl.fill_(profit)
    
    def _close_order(self, price: float, direction: int):
        """
        Close current position and realize P&L (matching Erlang close_order/2).
        
        Matches Erlang fx.erl lines 538-541:
        - U_Balance = Balance + Unrealized_PL
        - U_Realized_PL = Realized_PL + Unrealized_PL
        
        Args:
            price: Current market price (Quote)
            direction: Current position direction (1=long, -1=short)
        """
        # Get current unrealized P&L at closing price
        unrealized = self._calculate_unrealized_pnl(price)
        
        # DEBUG_DELETE: Log balance update to diagnose why balance never exceeds 300
        balance_before = self.balance.item()
        realized_before = self.realized_pnl.item()
        
        # Update balance and realized PnL (Erlang: U_Balance = A#account.balance + A#account.unrealized_PL)
        # Use explicit tensor operation to ensure in-place update works
        self.balance[0] = self.balance[0] + unrealized
        self.realized_pnl[0] = self.realized_pnl[0] + unrealized
        
        balance_after = self.balance.item()
        realized_after = self.realized_pnl.item()
        
        # DEBUG_DELETE: Log the balance update
        import logging
        logger = logging.getLogger('gpu_runtime')
        logger.info(
            f"DEBUG_DELETE _close_order: price={price:.6f}, unrealized={unrealized:.6f}, "
            f"balance_before={balance_before:.2f}, balance_after={balance_after:.2f}, "
            f"realized_before={realized_before:.2f}, realized_after={realized_after:.2f}"
        )
        
        # Clear position state
        self.entry_price.fill_(0.0)
        self.unrealized_pnl.fill_(0.0)
        self.position.fill_(0)
        self.units.fill_(0)
    
    def _calculate_unrealized_pnl(self, current_price: float) -> float:
        """
        Calculate unrealized P&L at a given price.
        
        Matches Erlang calculation:
        - Change = Quote - Entry
        - Profit = Action * Change * Units
        
        Args:
            current_price: Current market price
        
        Returns:
            Unrealized P&L
        """
        position = self.position.item()
        if position == 0:
            return 0.0
        
        entry = self.entry_price.item()
        units = self.units.item()
        
        # Erlang: Change = Quote - Entry, Profit = Action*Change*Units
        change = current_price - entry
        profit = position * change * units
        
        return profit
    
    def get_fitness(self) -> float:
        """
        Return final fitness (balance + unrealized P&L).
        
        Matches Erlang fx profit model:
        - Fitness = balance + unrealized_PL
        - Open positions count toward fitness (valued at current price)
        
        Returns:
            Scalar fitness value (total account value)
        """
        balance = self.balance.item()
        
        # Calculate unrealized PnL at current timestep
        unrealized = self._calculate_unrealized_pnl(self.prices[self.current_timestep].item())
        
        return balance + unrealized
    
    def get_unrealized_pnl(self) -> float:
        """
        Calculate current unrealized P&L if in position.
        
        Returns:
            Unrealized P&L (0 if flat)
        """
        current_price = self.prices[self.current_timestep].item()
        unrealized = self._calculate_unrealized_pnl(current_price)
        
        # DEBUG_DELETE: Log unrealized PnL calculation details
        import logging
        logger = logging.getLogger('gpu_runtime')
        position = self.position.item()
        entry = self.entry_price.item()
        units = self.units.item()
        logger.info(
            f"DEBUG_DELETE get_unrealized_pnl: position={position}, entry={entry:.6f}, "
            f"units={units}, current_timestep={self.current_timestep}, "
            f"current_price={current_price:.6f}, unrealized={unrealized:.6f}"
        )
        
        return unrealized
    
    def is_in_position(self) -> bool:
        """
        Check if currently holding position.
        
        Returns:
            True if in position, False if flat
        """
        return self.position.item() != 0
    
    def get_state_dict(self) -> dict:
        """
        Get current state for debugging/logging.
        
        Returns:
            Dict with current state values
        """
        return {
            'timestep': self.current_timestep,
            'entry_price': self.entry_price.item(),
            'position': self.position.item(),
            'units': self.units.item(),
            'balance': self.balance.item(),
            'realized_pnl': self.realized_pnl.item(),
            'unrealized_pnl': self.get_unrealized_pnl(),
            'in_position': self.is_in_position()
        }
    
    def memory_footprint(self) -> int:
        """
        Calculate GPU memory usage in bytes.
        
        Returns:
            Total bytes used by scape state
        """
        total_bytes = 0
        total_bytes += self.entry_price.element_size() * self.entry_price.nelement()
        total_bytes += self.realized_pnl.element_size() * self.realized_pnl.nelement()
        total_bytes += self.unrealized_pnl.element_size() * self.unrealized_pnl.nelement()
        total_bytes += self.balance.element_size() * self.balance.nelement()
        total_bytes += self.position.element_size() * self.position.nelement()
        total_bytes += self.units.element_size() * self.units.nelement()
        total_bytes += self.prices.element_size() * self.prices.nelement()
        return total_bytes


# ===================================================================
# Factory Function
# ===================================================================

def create_scape(config: Any, device: str = 'mps') -> FXScape:
    """
    Factory function to create scape from config.
    
    Args:
        config: ScapeConfig from spec
        device: Target device ('mps', 'cuda', 'cpu')
    
    Returns:
        Initialized FXScape
    """
    if config.type != 'fx_sim':
        raise ValueError(f"Unsupported scape type: {config.type}. Phase 1A only supports 'fx_sim'")
    
    return FXScape(config, device=device)

