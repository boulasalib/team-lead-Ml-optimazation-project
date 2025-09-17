"""
AGGRESSIVE ML Trading System - Main Execution
Optimized for maximum returns over longest possible backtest period
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from config import TRADING_CONFIG, DATA_CONFIG, MarketRegime
from data_handler import DataHandler
from feature_engineering import FeatureEngineer
from ml_models import MLModelManager
from portfolio_optimizer import PortfolioOptimizer

class AggressiveTradingSystem:
    """Complete aggressive ML trading system for maximum returns"""
    
    def __init__(self):
        self.config = TRADING_CONFIG
        self.data_config = DATA_CONFIG
        
        # Initialize components
        self.data_handler = DataHandler()
        self.feature_engineer = FeatureEngineer()
        self.ml_manager = MLModelManager(self.config)
        self.portfolio = PortfolioOptimizer(self.config)
        
        # Performance tracking
        self.trades = []
        self.daily_returns = []
        self.equity_curve = [self.config.initial_capital]
        self.portfolio_values = []
        
    def fetch_market_data(self) -> dict:
        """Fetch maximum historical data"""
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=self.data_config.lookback_days)).strftime('%Y-%m-%d')
        
        print(f"Fetching {self.data_config.lookback_days} days of data ({start_date} to {end_date})")
        
        data = self.data_handler.fetch_data(
            self.data_config.symbols, 
            start_date, 
            end_date
        )
        
        # Validate data quality
        data = self.data_handler.validate_data_quality(data)
        
        print(f"Final dataset: {len(data)} symbols with quality data")
        return data
    
    def train_models(self, data: dict, train_end_date: str):
        """Train ML models on all available data"""
        print(f"\nTraining models on data through {train_end_date}")
        print("=" * 60)
        
        successful_models = 0
        
        for symbol, df in data.items():
            # Filter training data
            train_data = df[df.index <= train_end_date].copy()
            
            if len(train_data) < self.config.min_history_days:
                continue
            
            # Generate features and targets
            features = self.feature_engineer.create_features(train_data)
            targets = self.feature_engineer.create_targets(train_data, horizon=5)
            
            if len(features) == 0 or len(targets) == 0:
                continue
            
            # Train model
            if self.ml_manager.train_model(symbol, features, targets):
                successful_models += 1
        
        print("=" * 60)
        print(f"Successfully trained models for {successful_models} symbols")
        
        # Print model info
        model_info = self.ml_manager.get_model_info()
        if model_info:
            print("\nModel Summary:")
            for symbol, info in model_info.items():
                print(f"  {symbol}: {info['type']} (Score: {info['score']:.3f}, Features: {info['features']})")
        
        return successful_models > 0
    
    def generate_signals(self, data: dict, current_date: pd.Timestamp) -> list:
        """Generate aggressive trading signals"""
        signals = []
        
        # Detect market regime using SPY or first available symbol
        market_proxy = data.get('SPY', list(data.values())[0])
        current_data = market_proxy[market_proxy.index <= current_date]
        regime = self.feature_engineer.detect_market_regime(current_data)
        
        for symbol, df in data.items():
            # Get current data up to date
            current_df = df[df.index <= current_date].copy()
            
            if len(current_df) < 100:  # Need minimum history
                continue
            
            # Generate features
            features = self.feature_engineer.create_features(current_df)
            
            if len(features) == 0:
                continue
            
            # Get prediction from ML model
            prediction, confidence = self.ml_manager.predict(symbol, features)
            
            if prediction == 0 or confidence < self.config.confidence_threshold:
                continue
            
            # Calculate current price and volatility
            current_price = current_df['Close'].iloc[-1]
            returns = current_df['Close'].pct_change().dropna()
            volatility = returns.iloc[-20:].std() * np.sqrt(252) if len(returns) >= 20 else 0.2
            
            # Create signal
            signal = self.portfolio.create_signal(
                symbol=symbol,
                timestamp=current_date,
                prediction=prediction,
                confidence=confidence,
                current_price=current_price,
                volatility=volatility,
                regime=regime
            )
            
            if signal:
                signals.append(signal)
        
        # Sort signals by potential return (confidence * expected_return / volatility)
        signals.sort(
            key=lambda s: (s.confidence * s.expected_return / (s.volatility + 0.01)), 
            reverse=True
        )
        
        # Limit signals based on available capital and risk budget
        portfolio_stats = self.portfolio.get_portfolio_stats()
        available_heat = self.config.max_portfolio_heat - portfolio_stats['portfolio_heat']
        
        # Allow more positions in good market conditions
        max_new_positions = max(3, min(10, int(available_heat / self.config.max_position_risk)))
        
        return signals[:max_new_positions]
    
    def execute_trading_day(self, data: dict, current_date: pd.Timestamp):
        """Execute complete trading day"""
        
        # Generate new signals
        signals = self.generate_signals(data, current_date)
        
        # Execute new trades
        new_trades = 0
        for signal in signals:
            current_price = data[signal.symbol].loc[data[signal.symbol].index <= current_date, 'Close'].iloc[-1]
            
            if self.portfolio.execute_trade(signal, current_price):
                new_trades += 1
                self.trades.append({
                    'date': current_date,
                    'symbol': signal.symbol,
                    'action': 'BUY',
                    'price': current_price,
                    'confidence': signal.confidence,
                    'expected_return': signal.expected_return,
                    'kelly_fraction': signal.kelly_fraction
                })
        
        # Manage existing positions
        current_prices = {}
        exits = 0
        
        for symbol in list(self.portfolio.positions.keys()):
            if symbol in data:
                symbol_data = data[symbol][data[symbol].index <= current_date]
                if len(symbol_data) > 0:
                    current_price = symbol_data['Close'].iloc[-1]
                    current_prices[symbol] = current_price
                    
                    # Check for exit
                    exit_result = self.portfolio.manage_position(symbol, current_price, current_date)
                    
                    if exit_result:
                        exits += 1
                        self.trades.append({
                            'date': current_date,
                            'symbol': symbol,
                            'action': 'SELL',
                            'price': current_price,
                            'profit': exit_result['net_profit'],
                            'return_pct': exit_result['return_pct'],
                            'days_held': exit_result['days_held'],
                            'exit_reason': exit_result['exit_reason']
                        })
        
        # Update portfolio value and equity curve
        portfolio_value = self.portfolio.get_portfolio_value(current_prices)
        daily_return = (portfolio_value / self.equity_curve[-1] - 1) if len(self.equity_curve) > 0 else 0
        
        self.portfolio_values.append(portfolio_value)
        self.equity_curve.append(portfolio_value)
        self.daily_returns.append(daily_return)
        
        return new_trades, exits, portfolio_value
    
    def run_backtest(self):
        """Run complete aggressive backtest"""
        print("=" * 80)
        print("AGGRESSIVE ML TRADING SYSTEM - MAXIMUM RETURNS BACKTEST")
        print("=" * 80)
        
        # Fetch data
        data = self.fetch_market_data()
        
        if len(data) < 5:
            print("Insufficient data - need at least 5 symbols")
            return
        
        # Calculate train/test split
        end_date = datetime.now()
        train_end = end_date - timedelta(days=self.data_config.train_test_split_days)
        train_end_str = train_end.strftime('%Y-%m-%d')
        
        print(f"\nTraining period: Start → {train_end_str}")
        print(f"Testing period: {train_end_str} → {end_date.strftime('%Y-%m-%d')}")
        
        # Train models
        if not self.train_models(data, train_end_str):
            print("Model training failed - cannot proceed")
            return
        
        # Get trading dates
        trading_dates = self.data_handler.get_trading_dates(data, train_end_str)
        
        if len(trading_dates) < 50:
            print(f"Insufficient trading days: {len(trading_dates)}")
            return
        
        print(f"\nBacktest period: {len(trading_dates)} trading days")
        print(f"Starting capital: ${self.config.initial_capital:,.0f}")
        print("=" * 80)
        
        # Main backtest loop
        total_trades = 0
        total_exits = 0
        
        for i, date in enumerate(trading_dates):
            new_trades, exits, portfolio_value = self.execute_trading_day(data, date)
            
            total_trades += new_trades
            total_exits += exits
            
            # Progress reporting
            if i % 50 == 0 or i == len(trading_dates) - 1:
                total_return = (portfolio_value / self.config.initial_capital - 1) * 100
                positions = len(self.portfolio.positions)
                heat = self.portfolio.get_portfolio_stats()['portfolio_heat']
                
                print(f"Day {i+1:3d}/{len(trading_dates)}: "
                      f"${portfolio_value:8,.0f} ({total_return:+6.1f}%) | "
                      f"Pos: {positions:2d} | Heat: {heat:4.1%} | "
                      f"Trades: {total_trades:3d}")
        
        print("=" * 80)
        print("BACKTEST COMPLETED")
        
        # Calculate and display results
        self.calculate_and_display_results()
    
    def calculate_and_display_results(self):
        """Calculate and display comprehensive performance metrics"""
        
        if len(self.daily_returns) == 0:
            print("No trading data to analyze")
            return
        
        # Basic metrics
        initial_capital = self.config.initial_capital
        final_capital = self.equity_curve[-1]
        total_return = (final_capital / initial_capital) - 1
        
        # Time metrics
        days = len(self.daily_returns)
        years = days / 252
        
        # Returns analysis
        returns = np.array(self.daily_returns)
        
        # Annualized metrics
        cagr = (1 + total_return) ** (1/years) - 1 if years > 0 else 0
        volatility = np.std(returns) * np.sqrt(252)
        
        # Risk metrics
        downside_returns = returns[returns < 0]
        downside_vol = np.std(downside_returns) * np.sqrt(252) if len(downside_returns) > 0 else 0
        
        # Drawdown analysis
        equity_series = pd.Series(self.equity_curve)
        running_max = equity_series.expanding().max()
        drawdown = (equity_series - running_max) / running_max
        max_drawdown = abs(drawdown.min())
        avg_drawdown = abs(drawdown[drawdown < 0].mean()) if any(drawdown < 0) else 0
        
        # Risk-adjusted returns
        risk_free_rate = 0.02  # 2% risk-free rate
        sharpe = (cagr - risk_free_rate) / volatility if volatility > 0 else 0
        sortino = (cagr - risk_free_rate) / downside_vol if downside_vol > 0 else 0
        calmar = cagr / max_drawdown if max_drawdown > 0 else 0
        
        # Trading metrics
        completed_trades = [t for t in self.trades if 'profit' in t]
        
        if completed_trades:
            profits = [t['profit'] for t in completed_trades]
            returns_pct = [t['return_pct'] for t in completed_trades]
            holding_periods = [t['days_held'] for t in completed_trades]
            
            win_trades = [p for p in profits if p > 0]
            loss_trades = [p for p in profits if p <= 0]
            
            win_rate = len(win_trades) / len(profits) if profits else 0
            avg_win = np.mean(win_trades) if win_trades else 0
            avg_loss = np.mean(loss_trades) if loss_trades else 0
            profit_factor = abs(sum(win_trades) / sum(loss_trades)) if loss_trades else float('inf')
            avg_return_per_trade = np.mean(returns_pct) if returns_pct else 0
            avg_holding_period = np.mean(holding_periods) if holding_periods else 0
            
            # Largest wins/losses
            best_trade = max(profits) if profits else 0
            worst_trade = min(profits) if profits else 0
            best_return = max(returns_pct) if returns_pct else 0
            worst_return = min(returns_pct) if returns_pct else 0
        else:
            win_rate = avg_win = avg_loss = profit_factor = 0
            avg_return_per_trade = avg_holding_period = 0
            best_trade = worst_trade = best_return = worst_return = 0
        
        # Display results
        print("\n" + "=" * 80)
        print("PERFORMANCE ANALYSIS - AGGRESSIVE ML TRADING SYSTEM")
        print("=" * 80)
        
        print(f"📊 PORTFOLIO PERFORMANCE")
        print(f"   Initial Capital:     ${initial_capital:>12,.0f}")
        print(f"   Final Capital:       ${final_capital:>12,.0f}")
        print(f"   Total Return:        {total_return:>12.1%}")
        print(f"   CAGR:                {cagr:>12.1%}")
        print(f"   Backtest Period:     {years:>12.1f} years")
        
        print(f"\n📈 RISK METRICS")
        print(f"   Volatility:          {volatility:>12.1%}")
        print(f"   Max Drawdown:        {max_drawdown:>12.1%}")
        print(f"   Avg Drawdown:        {avg_drawdown:>12.1%}")
        print(f"   Downside Volatility: {downside_vol:>12.1%}")
        
        print(f"\n⚡ RISK-ADJUSTED RETURNS")
        print(f"   Sharpe Ratio:        {sharpe:>12.2f}")
        print(f"   Sortino Ratio:       {sortino:>12.2f}")
        print(f"   Calmar Ratio:        {calmar:>12.2f}")
        
        print(f"\n💼 TRADING STATISTICS")
        print(f"   Total Trades:        {len(completed_trades):>12,d}")
        print(f"   Win Rate:            {win_rate:>12.1%}")
        print(f"   Profit Factor:       {profit_factor:>12.2f}")
        print(f"   Avg Return/Trade:    {avg_return_per_trade:>12.1%}")
        print(f"   Avg Holding Period:  {avg_holding_period:>12.1f} days")
        
        print(f"\n🏆 BEST/WORST TRADES")
        print(f"   Best Trade ($):      ${best_trade:>12,.0f}")
        print(f"   Worst Trade ($):     ${worst_trade:>12,.0f}")
        print(f"   Best Return (%):     {best_return:>12.1%}")
        print(f"   Worst Return (%):    {worst_return:>12.1%}")
        
        print("=" * 80)
        
        # Performance assessment
        if cagr > 0.15:  # 15%+ CAGR
            print("🚀 EXCELLENT: Achieved >15% CAGR!")
        elif cagr > 0.10:  # 10%+ CAGR
            print("✅ GOOD: Achieved >10% CAGR")
        elif cagr > 0.05:  # 5%+ CAGR
            print("⚠️  FAIR: Achieved >5% CAGR")
        else:
            print("❌ POOR: Below 5% CAGR")
        
        if sharpe > 1.5:
            print("🎯 OUTSTANDING: Sharpe Ratio >1.5!")
        elif sharpe > 1.0:
            print("👍 GOOD: Sharpe Ratio >1.0")
        elif sharpe > 0.5:
            print("📊 FAIR: Sharpe Ratio >0.5")
        else:
            print("📉 NEEDS IMPROVEMENT: Low Sharpe Ratio")
        
        print("=" * 80)


def main():
    """Run the aggressive trading system"""
    
    print("Initializing Aggressive ML Trading System...")
    system = AggressiveTradingSystem()
    
    try:
        system.run_backtest()
    except KeyboardInterrupt:
        print("\nBacktest interrupted by user")
    except Exception as e:
        print(f"\nError during backtest: {e}")
        import traceback
        traceback.print_exc()
    
    print("\nBacktest completed!")


if __name__ == "__main__":
    main()