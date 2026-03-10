# Stock Price Forecasting with Time Series Analysis

A comprehensive time series forecasting project using multiple algorithms including LSTM, ARIMA, and Prophet to predict stock prices with technical indicators.

## Overview

This project implements various time series forecasting techniques to predict stock prices. It includes feature engineering with technical indicators, multiple model comparisons, and backtesting strategies.

## Features

- **Data Collection**: Automated stock data fetching using yfinance
- **Technical Indicators**: RSI, MACD, Bollinger Bands, Moving Averages
- **Multiple Models**: LSTM, ARIMA, Prophet, Random Forest
- **Backtesting**: Strategy evaluation on historical data
- **Visualization**: Interactive plots with plotly
- **Performance Metrics**: RMSE, MAE, MAPE, Directional Accuracy

## Tech Stack

- Python 3.8+
- TensorFlow/Keras (LSTM)
- Prophet
- statsmodels (ARIMA)
- yfinance
- pandas, numpy
- plotly, matplotlib
- ta-lib (technical analysis)

## Project Structure

```
stock-price-forecasting/
├── data/                  # Historical stock data
├── models/                # Trained models
├── notebooks/             # Analysis notebooks
├── src/
│   ├── data_fetcher.py   # Data collection
│   ├── features.py       # Feature engineering
│   ├── lstm_model.py     # LSTM implementation
│   ├── arima_model.py    # ARIMA implementation
│   ├── prophet_model.py  # Prophet implementation
│   └── backtest.py       # Backtesting engine
├── visualizations/        # Generated plots
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Fetch stock data
```bash
python src/data_fetcher.py --ticker AAPL --start 2020-01-01 --end 2024-01-01
```

### Train LSTM model
```bash
python src/lstm_model.py --ticker AAPL --epochs 100 --lookback 60
```

### Run backtesting
```bash
python src/backtest.py --model models/lstm_model.h5 --ticker AAPL
```

## Results

### Model Performance (AAPL 2020-2024)

| Model | RMSE | MAE | MAPE | Directional Accuracy |
|-------|------|-----|------|---------------------|
| LSTM | 2.34 | 1.87 | 1.2% | 68.4% |
| Prophet | 3.12 | 2.45 | 1.8% | 62.1% |
| ARIMA | 3.89 | 3.21 | 2.3% | 59.7% |

## Key Features

1. **Advanced Feature Engineering**: 20+ technical indicators
2. **Ensemble Methods**: Combine multiple models for better predictions
3. **Walk-Forward Validation**: Realistic backtesting methodology
4. **Risk Management**: Stop-loss and position sizing

## Visualizations

- Price predictions with confidence intervals
- Technical indicator overlays
- Backtesting equity curves
- Feature importance analysis

## Future Enhancements

- Add sentiment analysis from news/social media
- Implement reinforcement learning for trading strategies
- Real-time prediction dashboard
- Multi-stock portfolio optimization

## Disclaimer

This project is for educational purposes only. Do not use these predictions for actual trading without proper risk assessment.

## License

MIT License

## Author

Ahmad Dawood
