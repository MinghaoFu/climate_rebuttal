#!/usr/bin/env python3

import numpy as np
from chimera_model import ChimeraForecaster
from datetime import datetime

def main():
    print("Loading ERSST data...")
    data = np.load('../ersst_monthly_downscaled_50d.npy')
    
    # Use only small subset for quick test
    data_small = data[:100, :10]  # 100 timesteps, 10 dimensions
    print(f"Using small subset: {data_small.shape}")
    
    # Normalize
    data_norm = (data_small - np.mean(data_small, axis=0)) / np.std(data_small, axis=0)
    
    # Split
    train_data = data_norm[:80]
    test_data = data_norm[80:]
    
    # Quick model
    forecaster = ChimeraForecaster(
        d_model=16,
        d_state=16,
        num_layers=1,
        learning_rate=1e-2,
        log_file=f'quick_test_{datetime.now().strftime("%H%M%S")}.log'
    )
    
    print("Quick training...")
    forecaster.fit(train_data, epochs=10, batch_size=2)
    
    print("Quick forecast...")
    forecasts = forecaster.predict(train_data[-20:], forecast_steps=10)
    
    # Metrics
    mse = np.mean((forecasts - test_data[:10]) ** 2)
    mae = np.mean(np.abs(forecasts - test_data[:10]))
    
    print(f"Quick Test Results:")
    print(f"MSE: {mse:.6f}")
    print(f"MAE: {mae:.6f}")

if __name__ == "__main__":
    main()