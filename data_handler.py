"""
Data fetching and preprocessing utilities
"""
import yfinance as yf
import pandas as pd
import numpy as np
from typing import Dict, List
import time
import warnings
warnings.filterwarnings('ignore')

class DataHandler:
    """Handles data fetching and basic preprocessing"""
    
    def __init__(self):
        self.data_cache = {}
    
    def fetch_data(self, symbols: List[str], start_date: str, end_date: str) -> Dict[str, pd.DataFrame]:
        """Fetch market data with error handling and caching"""
        data = {}
        
        print(f"Fetching data for {len(symbols)} symbols...")
        
        for i, symbol in enumerate(symbols):
            try:
                # Check cache first
                cache_key = f"{symbol}_{start_date}_{end_date}"
                if cache_key in self.data_cache:
                    data[symbol] = self.data_cache[cache_key]
                    continue
                
                ticker = yf.Ticker(symbol)
                df = ticker.history(start=start_date, end=end_date, auto_adjust=True)
                
                if not df.empty and len(df) > 100:  # Minimum data requirement
                    # Basic data cleaning
                    df = df.dropna()
                    
                    # Remove outliers (price changes > 50% in one day)
                    returns = df['Close'].pct_change()
                    df = df[abs(returns) < 0.5]
                    
                    # Cache and store
                    self.data_cache[cache_key] = df
                    data[symbol] = df
                    print(f"  {symbol}: {len(df)} days ✓")
                else:
                    print(f"  {symbol}: Insufficient data ✗")
                
                # Rate limiting
                if i % 5 == 0:
                    time.sleep(0.5)
                
            except Exception as e:
                print(f"  {symbol}: Failed - {str(e)[:50]}... ✗")
                continue
        
        print(f"Successfully loaded {len(data)} symbols")
        return data
    
    def get_trading_dates(self, data: Dict[str, pd.DataFrame], 
                         train_end: str) -> List[pd.Timestamp]:
        """Get sorted list of trading dates for backtesting"""
        all_dates = set()
        for df in data.values():
            test_dates = df[df.index > train_end].index
            all_dates.update(test_dates)
        
        return sorted(list(all_dates))
    
    def validate_data_quality(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Remove symbols with poor data quality"""
        valid_data = {}
        
        for symbol, df in data.items():
            # Check for minimum length
            if len(df) < 252:  # Less than 1 year
                continue
            
            # Check for excessive gaps
            max_gap = df.index.to_series().diff().max().days
            if max_gap > 7:  # More than 1 week gap
                continue
            
            # Check for zero volume days
            zero_volume_pct = (df['Volume'] == 0).mean()
            if zero_volume_pct > 0.05:  # More than 5% zero volume days
                continue
            
            valid_data[symbol] = df
        
        print(f"Data quality check: {len(valid_data)}/{len(data)} symbols passed")
        return valid_data