#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from chimera_model import ChimeraForecaster
from datetime import datetime

def load_ersst_data():
    """Load and normalize ERSST data"""
    print("Loading ERSST data...")
    data = np.load('../ersst_monthly_downscaled_50d.npy')
    print(f"Loaded ERSST data shape: {data.shape}")
    print(f"Data range: {data.min():.3f} to {data.max():.3f}")
    
    # Normalize the data (z-score)
    data_normalized = (data - np.mean(data, axis=0)) / np.std(data, axis=0)
    print(f"After normalization - range: {data_normalized.min():.3f} to {data_normalized.max():.3f}")
    
    return data_normalized

def calculate_metrics(predictions, targets):
    """Calculate MSE and MAE metrics"""
    mse = np.mean((predictions - targets) ** 2)
    mae = np.mean(np.abs(predictions - targets))
    return mse, mae

def main():
    # Load ERSST data
    data = load_ersst_data()
    
    # Use subset for faster testing
    data_subset = data[:500]  # Use first 500 timesteps
    print(f"Using subset shape: {data_subset.shape}")
    
    # Split data for training and testing
    train_size = int(0.8 * len(data_subset))
    train_data = data_subset[:train_size]
    test_data = data_subset[train_size:]
    
    print(f"Training data: {train_data.shape}")
    print(f"Test data: {test_data.shape}")
    
    # Setup logging
    log_file = f'chimera_ersst_test_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    
    print("Initializing Chimera forecaster...")
    forecaster = ChimeraForecaster(
        d_model=32,
        d_state=32,
        num_layers=2,
        learning_rate=1e-3,
        log_file=log_file
    )
    
    print("Training model...")
    forecaster.fit(train_data, epochs=20, batch_size=4)
    
    print("Generating forecasts...")
    input_seq = train_data[-50:]  
    forecast_steps = min(20, len(test_data))
    forecasts = forecaster.predict(input_seq, forecast_steps)
    
    print(f"Forecast shape: {forecasts.shape}")
    
    # Calculate metrics
    actual_test = test_data[:forecast_steps]
    mse, mae = calculate_metrics(forecasts, actual_test)
    
    # Log final metrics
    metrics_msg = f"Final Test Metrics - MSE: {mse:.6f}, MAE: {mae:.6f}"
    print(metrics_msg)
    
    # Write metrics to log file
    with open(log_file, 'a') as f:
        f.write(f"\n{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {metrics_msg}\n")
    
    print(f"\nResults logged to: {log_file}")
    print(f"MSE: {mse:.6f}")
    print(f"MAE: {mae:.6f}")

if __name__ == "__main__":
    main()