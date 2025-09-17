"""
Portfolio optimization and risk management - AGGRESSIVE VERSION
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from dataclasses import dataclass
from config import MarketRegime

@dataclass
class Signal:
    symbol: str
    timestamp: pd.Timestamp
    direction: int  # 1 for long, -1 for short
    confidence: float
    expected_return: float
    volatility: float
    stop_loss: float
    take_profit: float
    kelly_fraction: float
    regime: MarketRegime

@dataclass
class Position:
    symbol: str
    shares: int
    entry_price: float
    entry_date: pd.Timestamp
    stop_loss: float
    take_profit: float
    direction: int
    risk_amount: float
    expected_return: float

class PortfolioOptimizer:
    """AGGRESSIVE portfolio optimization for maximum returns"""
    
    def __init__(self, config):
        self.config = config
        self.positions: Dict[str, Position] = {}
        self.capital = config.initial_capital
        
    def calculate_kelly_fraction(self, win_prob: float, win_amount: float, 
                                loss_amount: float) -> float:
        """AGGRESSIVE Kelly criterion - maximize returns"""
        if loss_amount <= 0 or win_prob <= 0.5:
            return 0
        
        # Kelly formula: f = (p*b - q)/b where b = win/loss ratio
        b = win_amount / loss_amount
        kelly_raw = (win_prob * b - (1 - win_prob)) / b
        
        # MUCH MORE AGGRESSIVE multiplier and bounds
        kelly_aggressive = kelly_raw * self.config.kelly_multiplier
        
        # Aggressive bounds based on confidence - GO BIG
        min_size = 0.02   # 2% minimum (was 1%)
        max_size = min(0.25, 0.08 + (win_prob - 0.5) * 0.4)  # Up to 25% for high confidence
        
        return max(min_size, min(max_size, kelly_aggressive))
    
    def estimate_expected_return(self, confidence: float, regime: MarketRegime, 
                               volatility: float) -> float:
        """AGGRESSIVE expected return estimation"""
        
        # Much higher base returns
        base_return = 0.015 + (confidence - 0.5) * 0.08  # 1.5% to 5.5%
        
        # AGGRESSIVE regime-based adjustments
        regime_multipliers = {
            MarketRegime.BULL_TREND: 1.8,      # Much higher in bull markets
            MarketRegime.BEAR_TREND: 0.6,      # Still trade bear markets
            MarketRegime.HIGH_VOLATILITY: 1.6,  # Love volatility
            MarketRegime.LOW_VOLATILITY: 1.0,
            MarketRegime.RANGE_BOUND: 1.2       # Even range-bound can be profitable
        }
        
        # Volatility boost (higher vol = higher potential return)
        vol_boost = min(2.0, 1 + volatility * 3)
        
        expected_return = base_return * regime_multipliers[regime] * vol_boost
        
        return min(0.12, max(0.01, expected_return))  # Cap at 12%, min 1%
    
    def calculate_position_size(self, signal: Signal, current_price: float) -> int:
        """AGGRESSIVE position sizing for maximum opportunity"""
        
        # Use maximum available capital with leverage
        available_capital = self.capital * self.config.max_leverage
        
        # Risk-based position sizing (much more aggressive)
        risk_capital = available_capital * signal.kelly_fraction
        
        # Minimal transaction costs for backtesting
        total_cost_rate = self.config.commission + self.config.slippage
        effective_capital = risk_capital / (1 + total_cost_rate)
        
        # Calculate shares
        shares = int(effective_capital / current_price)
        
        # Portfolio heat check - but allow much higher risk
        position_risk = self.calculate_position_risk(shares, current_price, signal.stop_loss)
        current_heat = self.get_portfolio_heat()
        
        # Only scale down if absolutely necessary
        if current_heat + position_risk > self.config.max_portfolio_heat:
            max_risk = self.config.max_portfolio_heat - current_heat
            if max_risk > 0.01:  # Still allow 1% minimum
                max_shares = int(max_risk * self.capital / 
                               abs(current_price - signal.stop_loss))
                shares = min(shares, max_shares)
            else:
                shares = 0
        
        return max(0, shares)
    
    def calculate_position_risk(self, shares: int, entry_price: float, 
                              stop_loss: float) -> float:
        """Calculate position risk as fraction of portfolio"""
        if shares == 0:
            return 0
        
        position_value = shares * entry_price
        max_loss = abs(position_value * (entry_price - stop_loss) / entry_price)
        
        return max_loss / self.capital
    
    def get_portfolio_heat(self) -> float:
        """Calculate current portfolio heat (total risk exposure)"""
        total_risk = 0
        for position in self.positions.values():
            total_risk += position.risk_amount
        
        return total_risk / self.capital if self.capital > 0 else 0
    
    def generate_stop_take_levels(self, current_price: float, expected_return: float,
                                volatility: float, direction: int, confidence: float) -> Tuple[float, float]:
        """AGGRESSIVE stop loss and take profit levels"""
        
        # Wider stops for bigger wins - based on volatility and confidence
        base_stop_pct = max(0.03, min(0.08, volatility * 2))  # 3% to 8% stops
        
        # Adjust stop based on confidence - higher confidence = wider stop
        confidence_multiplier = 0.7 + (confidence - 0.5) * 0.6  # 0.7x to 1.0x
        stop_pct = base_stop_pct * confidence_multiplier
        
        if direction == 1:  # Long position
            stop_loss = current_price * (1 - stop_pct)
            
            # AGGRESSIVE take profits - aim for 3-5x risk/reward
            risk_amount = current_price - stop_loss
            reward_multiplier = 3.5 + confidence * 2  # 3.5x to 5.5x reward
            take_profit = current_price + (risk_amount * reward_multiplier)
            
        else:  # Short position
            stop_loss = current_price * (1 + stop_pct)
            risk_amount = stop_loss - current_price
            reward_multiplier = 3.5 + confidence * 2
            take_profit = current_price - (risk_amount * reward_multiplier)
        
        return stop_loss, take_profit
    
    def create_signal(self, symbol: str, timestamp: pd.Timestamp, prediction: int,
                     confidence: float, current_price: float, volatility: float,
                     regime: MarketRegime) -> Signal:
        """Create trading signal with aggressive parameters"""
        
        if prediction != 1 or confidence < self.config.confidence_threshold:
            return None
        
        # Estimate expected return
        expected_return = self.estimate_expected_return(confidence, regime, volatility)
        
        # Generate stop/take levels
        stop_loss, take_profit = self.generate_stop_take_levels(
            current_price, expected_return, volatility, prediction, confidence
        )
        
        # Calculate Kelly fraction
        win_prob = confidence
        win_amount = (take_profit - current_price) / current_price
        loss_amount = (current_price - stop_loss) / current_price
        
        kelly_fraction = self.calculate_kelly_fraction(win_prob, win_amount, loss_amount)
        
        if kelly_fraction < 0.01:  # Minimum viable position
            return None
        
        return Signal(
            symbol=symbol,
            timestamp=timestamp,
            direction=prediction,
            confidence=confidence,
            expected_return=expected_return,
            volatility=volatility,
            stop_loss=stop_loss,
            take_profit=take_profit,
            kelly_fraction=kelly_fraction,
            regime=regime
        )
    
    def execute_trade(self, signal: Signal, current_price: float) -> bool:
        """Execute trade with aggressive sizing"""
        
        if signal.symbol in self.positions:
            return False  # Already have position
        
        # Calculate position size
        shares = self.calculate_position_size(signal, current_price)
        
        if shares == 0:
            return False
        
        # Calculate costs and risk
        position_value = shares * current_price
        total_costs = position_value * (self.config.commission + self.config.slippage)
        risk_amount = position_value * abs(current_price - signal.stop_loss) / current_price
        
        # Execute trade
        self.capital -= position_value + total_costs
        
        position = Position(
            symbol=signal.symbol,
            shares=shares,
            entry_price=current_price,
            entry_date=signal.timestamp,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            direction=signal.direction,
            risk_amount=risk_amount,
            expected_return=signal.expected_return
        )
        
        self.positions[signal.symbol] = position
        return True
    
    def manage_position(self, symbol: str, current_price: float, 
                       current_date: pd.Timestamp) -> Dict:
        """AGGRESSIVE position management with trailing stops"""
        
        if symbol not in self.positions:
            return None
        
        position = self.positions[symbol]
        days_held = (current_date - position.entry_date).days
        
        # Calculate current P&L
        if position.direction == 1:  # Long
            unrealized_pnl = (current_price - position.entry_price) * position.shares
            return_pct = (current_price / position.entry_price) - 1
        else:  # Short
            unrealized_pnl = (position.entry_price - current_price) * position.shares
            return_pct = (position.entry_price / current_price) - 1
        
        exit_trade = False
        exit_reason = ""
        
        # Exit conditions
        if position.direction == 1:
            # Long position exits
            if current_price <= position.stop_loss:
                exit_trade = True
                exit_reason = "Stop Loss"
            elif current_price >= position.take_profit:
                exit_trade = True
                exit_reason = "Take Profit"
            elif return_pct > 0.04:  # 4% profit - implement aggressive trailing
                # Trailing stop at 75% of current profit
                trailing_stop = position.entry_price + (current_price - position.entry_price) * 0.75
                if trailing_stop > position.stop_loss:
                    position.stop_loss = trailing_stop
            elif days_held >= self.config.max_holding_days and return_pct < 0.005:
                exit_trade = True
                exit_reason = "Time Exit"
        
        if exit_trade:
            # Calculate final P&L including costs
            gross_proceeds = position.shares * current_price
            exit_costs = gross_proceeds * (self.config.commission + self.config.slippage)
            net_proceeds = gross_proceeds - exit_costs
            
            # Update capital
            self.capital += net_proceeds
            
            # Calculate final profit
            total_costs = position.shares * position.entry_price * (self.config.commission + self.config.slippage) + exit_costs
            net_profit = net_proceeds - (position.shares * position.entry_price) - total_costs
            
            trade_result = {
                'symbol': symbol,
                'exit_date': current_date,
                'exit_price': current_price,
                'shares': position.shares,
                'entry_price': position.entry_price,
                'days_held': days_held,
                'gross_profit': unrealized_pnl,
                'net_profit': net_profit,
                'return_pct': return_pct,
                'exit_reason': exit_reason
            }
            
            # Remove position
            del self.positions[symbol]
            
            return trade_result
        
        return None
    
    def get_portfolio_value(self, current_prices: Dict[str, float]) -> float:
        """Calculate total portfolio value"""
        cash = self.capital
        positions_value = 0
        
        for symbol, position in self.positions.items():
            if symbol in current_prices:
                positions_value += position.shares * current_prices[symbol]
        
        return cash + positions_value
    
    def get_portfolio_stats(self) -> Dict:
        """Get current portfolio statistics"""
        total_positions = len(self.positions)
        total_risk = sum(pos.risk_amount for pos in self.positions.values())
        portfolio_heat = total_risk / self.capital if self.capital > 0 else 0
        
        return {
            'cash': self.capital,
            'positions': total_positions,
            'portfolio_heat': portfolio_heat,
            'total_risk': total_risk
        }