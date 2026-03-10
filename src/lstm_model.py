"""
LSTM Model for Stock Price Forecasting
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import argparse
from pathlib import Path
import joblib


def create_sequences(data, lookback=60):
    """Create sequences for LSTM training"""
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i-lookback:i])
        y.append(data[i])
    return np.array(X), np.array(y)


def build_lstm_model(input_shape, layers=[50, 50], dropout=0.2):
    """Build LSTM model architecture"""
    model = Sequential()

    # First LSTM layer
    model.add(LSTM(layers[0], return_sequences=True, input_shape=input_shape))
    model.add(Dropout(dropout))

    # Additional LSTM layers
    for units in layers[1:]:
        model.add(LSTM(units, return_sequences=True))
        model.add(Dropout(dropout))

    # Final LSTM layer
    model.add(LSTM(layers[-1]))
    model.add(Dropout(dropout))

    # Output layer
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mse', metrics=['mae'])

    return model


def train_model(data_path, lookback=60, epochs=100, batch_size=32):
    """Train LSTM model on stock data"""
    # Load data
    df = pd.read_csv(data_path)
    prices = df['Close'].values.reshape(-1, 1)

    # Scale data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(prices)

    # Create sequences
    X, y = create_sequences(scaled_data, lookback)

    # Split data (80/20)
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Reshape for LSTM [samples, time steps, features]
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    # Build model
    model = build_lstm_model(input_shape=(lookback, 1))

    print(model.summary())

    # Callbacks
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    checkpoint = ModelCheckpoint('models/best_lstm_model.h5', save_best_only=True)

    # Train model
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        callbacks=[early_stop, checkpoint],
        verbose=1
    )

    # Evaluate
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    # Inverse transform predictions
    train_pred = scaler.inverse_transform(train_pred)
    test_pred = scaler.inverse_transform(test_pred)
    y_train_actual = scaler.inverse_transform(y_train)
    y_test_actual = scaler.inverse_transform(y_test)

    # Calculate metrics
    train_rmse = np.sqrt(mean_squared_error(y_train_actual, train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test_actual, test_pred))
    test_mae = mean_absolute_error(y_test_actual, test_pred)
    test_mape = np.mean(np.abs((y_test_actual - test_pred) / y_test_actual)) * 100

    print("\n" + "="*50)
    print("MODEL PERFORMANCE")
    print("="*50)
    print(f"Train RMSE: {train_rmse:.2f}")
    print(f"Test RMSE: {test_rmse:.2f}")
    print(f"Test MAE: {test_mae:.2f}")
    print(f"Test MAPE: {test_mape:.2f}%")

    # Calculate directional accuracy
    actual_direction = np.diff(y_test_actual.flatten()) > 0
    pred_direction = np.diff(test_pred.flatten()) > 0
    directional_accuracy = np.mean(actual_direction == pred_direction) * 100
    print(f"Directional Accuracy: {directional_accuracy:.2f}%")

    # Save scaler
    joblib.dump(scaler, 'models/scaler.pkl')

    return model, history


def main():
    parser = argparse.ArgumentParser(description='Train LSTM for stock price forecasting')
    parser.add_argument('--data', type=str, required=True, help='Path to stock data CSV')
    parser.add_argument('--lookback', type=int, default=60, help='Lookback window')
    parser.add_argument('--epochs', type=int, default=100, help='Training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')

    args = parser.parse_args()

    # Create models directory
    Path('models').mkdir(exist_ok=True)

    # Train model
    print("Training LSTM model...")
    model, history = train_model(args.data, args.lookback, args.epochs, args.batch_size)

    print("\nModel saved to models/best_lstm_model.h5")


if __name__ == "__main__":
    main()
