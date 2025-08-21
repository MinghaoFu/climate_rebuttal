#!/usr/bin/env python3

import numpy as np
import torch
from chimera_model import ChimeraForecaster

def test_basic_functionality():
    """Test basic model functionality with small data"""
    print("Testing basic functionality...")
    
    # Create small test data
    test_data = np.random.randn(100, 5)  # 100 timesteps, 5 dimensions
    print(f"Test data shape: {test_data.shape}")
    
    # Initialize small model
    forecaster = ChimeraForecaster(
        d_model=16,
        d_state=16,
        num_layers=1,
        learning_rate=1e-3,
        log_file='test_simple.log'
    )
    
    print("Training for 5 epochs...")
    forecaster.fit(test_data[:80], epochs=5, batch_size=4)
    
    print("Testing prediction...")
    forecasts = forecaster.predict(test_data[-20:], forecast_steps=5)
    print(f"Forecast shape: {forecasts.shape}")
    
    print("Basic test passed!")
    return True

if __name__ == "__main__":
    test_basic_functionality()