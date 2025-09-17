# Aggressive ML Trading System

A machine learning–driven trading and backtesting framework optimized for maximum returns.  
This system integrates data fetching, feature engineering, predictive modeling, portfolio optimization, and backtesting into a single pipeline.

---

## Features
- Data Handling
  - Fetches historical market data using yfinance
  - Cleans data, removes outliers, validates quality

- Machine Learning Models
  - Trains multiple models per asset with cross-validation
  - Uses ensemble modeling for stronger predictions
  - Predicts short-term price direction and magnitude

- Trading Engine
  - Detects market regimes (bull, bear, volatility states)
  - Generates buy/sell signals based on confidence, volatility, and expected returns
  - Executes trades with aggressive risk settings:
    - Position risk: up to 8%
    - Portfolio heat: up to 25%
    - Leverage: up to 2.5x
    - Kelly-based position sizing

- Portfolio Management
  - Tracks open positions, exits with trailing stops and holding limits
  - Optimizes signal selection based on risk and capital

- Backtesting & Metrics
  - Simulates multi-year historical performance
  - Reports:
    - CAGR, Volatility, Max Drawdown
    - Sharpe, Sortino, Calmar ratios
    - Win rate, profit factor, average returns
    - Best/worst trades

---

## Installation
Clone this repo and install dependencies:

```bash
git clone https://github.com/your-username/aggressive-ml-trading-system.git
cd aggressive-ml-trading-system
pip install -r requirements.txt
