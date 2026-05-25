import pandas as pd
import numpy as np
import yfinance as yf
import warnings

# Suppress yfinance warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)

def fetch_and_engineer_data():
    print("Fetching market data from Yahoo Finance...")
    
    # Ingest Crude Oil (CL=F), US Dollar Index (DX-Y=F), and Oil VIX (^OVX)
    tickers = {"oil": "CL=F", "usd": "UUP", "ovx": "^OVX"}
    
    # Download data
    data = yf.download(list(tickers.values()), start="2020-01-01", progress=False)
    
    # Clean multi-index columns from yfinance
    df = pd.DataFrame()
    for nick, ticker in tickers.items():
        # Handle cases where column names might be slightly different depending on yfinance version
        try:
            df[f"{nick}_close"] = data["Close", ticker] if isinstance(data.columns, pd.MultiIndex) else data["Close"][ticker]
            if "Volume" in data:
                df[f"{nick}_volume"] = data["Volume", ticker] if isinstance(data.columns, pd.MultiIndex) else data["Volume"][ticker]
        except KeyError:
            print(f"Warning: Could not parse data for {ticker}")

    # Forward fill missing values (e.g., if one market is closed for a holiday while others are open)
    df = df.ffill().dropna()
    print(df.head())


    print("Engineering macroeconomic features...")
    # 1. Feature Engineering (Inputs)
    df["oil_return"] = df["oil_close"].pct_change()
    df["oil_rolling_vol_5d"] = df["oil_return"].rolling(window=5).std()
    df["usd_return_3d"] = df["usd_close"].pct_change(periods=3)
    
    # OVX Momentum (Current VIX / VIX 5 days ago)
    df["ovx_momentum"] = df["ovx_close"] / df["ovx_close"].shift(5)

    # 2. Define Target Variable (Output)
    # We want to predict the NEXT day's volatility proxy (absolute return)
    df["next_day_abs_return"] = df["oil_return"].shift(-1).abs()
    
    # High volatility event = next day's movement is in the top 20% of the past 90 days
    rolling_80th = df["next_day_abs_return"].rolling(window=90).quantile(0.80)
    df["target"] = (df["next_day_abs_return"] > rolling_80th).astype(int)

    # Clean up any NaN values created by rolling windows and shifts
    final_df = df.dropna().copy()
    
    # Keep only the features we will use for training, plus the target
    feature_cols = ["oil_rolling_vol_5d", "usd_return_3d", "ovx_momentum", "target"]
    
    print("Data pipeline execution complete.")
    return final_df[feature_cols]

if __name__ == "__main__":
    # Test the pipeline locally
    processed_data = fetch_and_engineer_data()
    print("\n--- Pipeline Output Snapshot ---")
    print(processed_data.tail())
    print("\nTarget Class Distribution:")
    print(processed_data["target"].value_counts(normalize=True))