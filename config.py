"""
Configuration settings for the trading system
"""
from dataclasses import dataclass
from enum import Enum
from typing import List

class MarketRegime(Enum):
    BULL_TREND = "bull_trend"
    BEAR_TREND = "bear_trend"
    HIGH_VOLATILITY = "high_volatility"
    LOW_VOLATILITY = "low_volatility"
    RANGE_BOUND = "range_bound"

@dataclass
class TradingConfig:
    # Capital Management - AGGRESSIVE SETTINGS FOR HIGHER RETURNS
    initial_capital: float = 100000
    max_position_risk: float = 0.08  # INCREASED to 8% per trade
    max_portfolio_heat: float = 0.25  # INCREASED to 25% total portfolio risk
    max_leverage: float = 2.5  # INCREASED leverage
    kelly_multiplier: float = 0.8  # MUCH MORE AGGRESSIVE (was 0.25)
    confidence_threshold: float = 0.52  # LOWER threshold for more trades
    
    # Transaction Costs (minimal for backtesting)
    commission: float = 0.0002  # Very low
    slippage: float = 0.0001    # Minimal slippage
    borrow_rate: float = 0.03 / 252  # Lower borrow rate
    
    # Trading Parameters - MORE AGGRESSIVE
    min_return_threshold: float = 0.001  # Just 0.1% minimum
    max_holding_days: int = 45  # Longer holding for trends
    trailing_stop_pct: float = 0.025  # Wider trailing stop
    
    # Model Parameters - MORE MODELS FOR BETTER PERFORMANCE
    min_history_days: int = 200  # Reduced for more symbols
    min_accuracy_threshold: float = 0.505  # Much lower threshold
    cv_folds: int = 4
    ensemble_size: int = 3  # Use top 3 models as ensemble

@dataclass
class DataConfig:
    # Extended high-quality symbol list for maximum opportunity
    symbols: List[str] = None
    lookback_days: int = 2555  # 7 YEARS of data (was 3)
    train_test_split_days: int = 730  # 2 year test period
    
    def __post_init__(self):
        if self.symbols is None:
            self.symbols = [
                # Large cap tech (high momentum potential)
                'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'NFLX',
                # Growth and momentum stocks
                'AMD', 'CRM', 'ADBE', 'PYPL', 'SHOP', 'SQ', 'ROKU', 'ZM', 'DOCU',
                # High beta growth stocks
                'PLTR', 'SNOW', 'CRWD', 'NET', 'DDOG', 'OKTA', 'MDB', 'ZS',
                # Financial high beta
                'BAC', 'JPM', 'GS', 'MS', 'C', 'WFC',
                # Energy and materials (cyclical)
                'XOM', 'CVX', 'COP', 'EOG', 'FCX', 'NEM',
                # REITs and utilities (for diversification)
                'AMT', 'PLD', 'EXR', 'NEE', 'DUK',
                # Consumer discretionary
                'HD', 'LOW', 'NKE', 'SBUX', 'DIS', 'BABA', 'JD',
                # Biotech (high volatility/return potential)
                'GILD', 'BIIB', 'MRNA', 'BNTX', 'REGN',
                # Market ETFs for regime detection and trading
                'SPY', 'QQQ', 'IWM', 'XLF', 'XLK', 'XLE', 'XLV', 'XLI', 'XLU',
                # Sector rotation plays
                'SMH', 'IBB', 'XRT', 'KRE', 'GDX', 'USO'
            ]

# Global instances
TRADING_CONFIG = TradingConfig()
DATA_CONFIG = DataConfig()