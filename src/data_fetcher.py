"""
Stock data fetcher using yfinance
"""

import yfinance as yf
import pandas as pd
import argparse
from pathlib import Path


def fetch_stock_data(ticker, start_date, end_date, interval='1d'):
    """Fetch historical stock data"""
    print(f"Fetching data for {ticker} from {start_date} to {end_date}...")

    stock = yf.Ticker(ticker)
    df = stock.history(start=start_date, end=end_date, interval=interval)

    if df.empty:
        raise ValueError(f"No data found for ticker {ticker}")

    # Add technical indicators
    df = add_technical_indicators(df)

    return df


def add_technical_indicators(df):
    """Add technical indicators to dataframe"""
    # Moving averages
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()

    # MACD
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # Bollinger Bands
    df['BB_Middle'] = df['Close'].rolling(window=20).mean()
    bb_std = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
    df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)

    # Volatility
    df['Returns'] = df['Close'].pct_change()
    df['Volatility'] = df['Returns'].rolling(window=20).std()

    return df


def main():
    parser = argparse.ArgumentParser(description='Fetch stock price data')
    parser.add_argument('--ticker', type=str, required=True, help='Stock ticker symbol')
    parser.add_argument('--start', type=str, required=True, help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, required=True, help='End date (YYYY-MM-DD)')
    parser.add_argument('--interval', type=str, default='1d', help='Data interval')
    parser.add_argument('--output', type=str, default=None, help='Output file path')

    args = parser.parse_args()

    # Fetch data
    df = fetch_stock_data(args.ticker, args.start, args.end, args.interval)

    # Save data
    if args.output is None:
        output_path = f"data/{args.ticker}_{args.start}_{args.end}.csv"
    else:
        output_path = args.output

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path)

    print(f"\nData saved to {output_path}")
    print(f"Shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())


if __name__ == "__main__":
    main()
