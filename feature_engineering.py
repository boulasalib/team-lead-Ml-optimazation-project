"""
Feature engineering for trading signals
"""
import pandas as pd
import numpy as np
from typing import Dict
from config import MarketRegime

class FeatureEngineer:
    """Creates predictive features from price/volume data"""
    
    def __init__(self):
        self.feature_importance = {}
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create streamlined feature set with higher predictive power"""
        features = pd.DataFrame(index=df.index)
        
        # Price series
        close = df['Close']
        volume = df['Volume']
        returns = close.pct_change()
        
        # === MOMENTUM FEATURES (most important) ===
        # Multi-timeframe momentum with acceleration
        for period in [5, 10, 20]:
            momentum = close.pct_change(period)
            features[f'momentum_{period}'] = momentum
            features[f'momentum_rank_{period}'] = momentum.rolling(60).rank(pct=True)
        
        # === VOLATILITY FEATURES ===
        # Volatility regime detection
        for period in [10, 20]:
            vol = returns.rolling(period).std()
            features[f'volatility_{period}'] = vol
            features[f'vol_regime_{period}'] = (vol > vol.rolling(60).mean() * 1.2).astype(int)
        
        # === VOLUME FEATURES ===
        # Volume-price relationship
        volume_ma = volume.rolling(20).mean()
        features['volume_ratio'] = volume / (volume_ma + 1e-8)
        features['volume_price_trend'] = features['volume_ratio'] * np.sign(returns.rolling(3).mean())
        
        # === TECHNICAL INDICATORS (simplified) ===
        # Moving average trends
        sma_20 = close.rolling(20).mean()
        sma_50 = close.rolling(50).mean()
        features['ma_trend'] = (sma_20 - sma_50) / sma_50
        features['price_vs_ma20'] = (close - sma_20) / sma_20
        
        # RSI (single period)
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-8)
        features['rsi'] = 100 - (100 / (1 + rs))
        features['rsi_normalized'] = (features['rsi'] - 50) / 50
        
        # === MEAN REVERSION FEATURES ===
        # Bollinger Bands
        bb_middle = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        features['bb_position'] = (close - bb_middle) / (2 * bb_std + 1e-8)
        
        # === STATISTICAL FEATURES ===
        # Price percentiles (regime detection)
        features['price_percentile'] = close.rolling(252).rank(pct=True)
        
        # Autocorrelation (momentum persistence)
        features['momentum_persistence'] = returns.rolling(20).apply(
            lambda x: x.autocorr(lag=1) if len(x) > 5 else 0, raw=False
        )
        
        # === INTERACTION FEATURES ===
        # Momentum + Volume
        features['momentum_volume'] = features['momentum_10'] * features['volume_ratio']
        
        # Trend + Volatility
        features['trend_vol_ratio'] = features['ma_trend'] / (features['volatility_20'] + 1e-8)
        
        # Clean features
        features = features.fillna(method='ffill').fillna(0)
        features = features.replace([np.inf, -np.inf], 0)
        
        # Clip extreme values (reduce noise)
        for col in features.columns:
            q01, q99 = features[col].quantile([0.01, 0.99])
            features[col] = features[col].clip(q01, q99)
        
        return features
    
    def create_targets(self, df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
        """Create improved target variables"""
        targets = pd.DataFrame(index=df.index)
        
        close = df['Close']
        
        # Forward returns
        future_return = close.shift(-horizon) / close - 1
        
        # More aggressive threshold for stronger signals
        targets['direction'] = (future_return > 0.002).astype(int)  # 0.2% minimum
        
        # High confidence target (for filtering)
        targets['strong_signal'] = (abs(future_return) > 0.01).astype(int)  # 1% moves
        
        # Maximum favorable excursion (for take profits)
        future_high = df['High'].shift(-horizon).rolling(horizon).max()
        targets['max_gain'] = (future_high / close - 1).fillna(0)
        
        return targets
    
    def detect_market_regime(self, df: pd.DataFrame) -> MarketRegime:
        """Enhanced regime detection"""
        if len(df) < 60:
            return MarketRegime.RANGE_BOUND
        
        close = df['Close']
        returns = close.pct_change()
        
        # Trend strength (multiple timeframes)
        trend_short = close.iloc[-20] / close.iloc[-40] - 1  # 20-day vs 40-day
        trend_medium = close.iloc[-20] / close.iloc[-60] - 1  # 20-day vs 60-day
        
        # Volatility regime
        recent_vol = returns.iloc[-20:].std() * np.sqrt(252)
        historical_vol = returns.iloc[-252:].std() * np.sqrt(252)
        vol_ratio = recent_vol / (historical_vol + 1e-8)
        
        # Enhanced regime classification
        if vol_ratio > 1.4:  # High volatility
            return MarketRegime.HIGH_VOLATILITY
        elif vol_ratio < 0.6:  # Low volatility
            return MarketRegime.LOW_VOLATILITY
        elif trend_short > 0.02 and trend_medium > 0.03:  # Strong uptrend
            return MarketRegime.BULL_TREND
        elif trend_short < -0.02 and trend_medium < -0.03:  # Strong downtrend
            return MarketRegime.BEAR_TREND
        else:
            return MarketRegime.RANGE_BOUND
    
    def get_feature_importance(self, symbol: str) -> Dict[str, float]:
        """Return feature importance for analysis"""
        return self.feature_importance.get(symbol, {})