#!/usr/bin/env python3

import numpy as np
import torch
import torch.nn as nn
import logging
from datetime import datetime

class MinimalChimera(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, num_layers=2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Simple LSTM-based architecture
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, input_dim)
        
    def forward(self, x, forecast_steps=1):
        # x shape: (batch, seq_len, input_dim)
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Use last hidden state for forecasting
        forecasts = []
        hidden = h_n
        cell = c_n
        
        # Start with last input
        last_input = x[:, -1:, :]  # (batch, 1, input_dim)
        
        for _ in range(forecast_steps):
            lstm_out, (hidden, cell) = self.lstm(last_input, (hidden, cell))
            forecast = self.output_layer(lstm_out)
            forecasts.append(forecast)
            last_input = forecast  # Use prediction as next input
        
        return torch.cat(forecasts, dim=1)  # (batch, forecast_steps, input_dim)

class MinimalForecaster:
    def __init__(self, input_dim, hidden_dim=32, num_layers=2, lr=1e-3, log_file='minimal.log'):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = MinimalChimera(input_dim, hidden_dim, num_layers).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        
        # Setup logging
        logging.basicConfig(
            filename=log_file,
            level=logging.INFO,
            format='%(asctime)s - %(message)s',
            filemode='a'
        )
        self.logger = logging.getLogger(__name__)
        
    def fit(self, data, epochs=50, batch_size=8, seq_len=20, pred_len=5):
        """Fit model on time series data"""
        n_times, n_dims = data.shape
        
        # Create sequences
        sequences = []
        targets = []
        
        for i in range(n_times - seq_len - pred_len + 1):
            sequences.append(data[i:i+seq_len])
            targets.append(data[i+seq_len:i+seq_len+pred_len])
        
        if len(sequences) == 0:
            print(f"Not enough data for seq_len={seq_len}, pred_len={pred_len}")
            return
        
        sequences = torch.FloatTensor(np.array(sequences)).to(self.device)
        targets = torch.FloatTensor(np.array(targets)).to(self.device)
        
        dataset = torch.utils.data.TensorDataset(sequences, targets)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        self.model.train()
        self.logger.info(f"Training started - {len(sequences)} sequences")
        
        for epoch in range(epochs):
            total_loss = 0
            num_batches = 0
            
            for batch_x, batch_y in dataloader:
                self.optimizer.zero_grad()
                predictions = self.model(batch_x, forecast_steps=pred_len)
                loss = self.criterion(predictions, batch_y)
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / num_batches
            if epoch % 10 == 0:
                msg = f'Epoch {epoch:3d} - Loss: {avg_loss:.6f}'
                print(msg)
                self.logger.info(msg)
        
        final_msg = f"Training completed - Final Loss: {avg_loss:.6f}"
        print(final_msg)
        self.logger.info(final_msg)
    
    def predict(self, input_seq, forecast_steps):
        """Generate forecasts"""
        self.model.eval()
        with torch.no_grad():
            input_tensor = torch.FloatTensor(input_seq).unsqueeze(0).to(self.device)
            forecasts = self.model(input_tensor, forecast_steps=forecast_steps)
            return forecasts.cpu().numpy().squeeze(0)

def main():
    print("Loading ERSST data...")
    try:
        data = np.load('../ersst_monthly_downscaled_50d.npy')
        print(f"Loaded data shape: {data.shape}")
        
        # Use reasonable subset
        data_subset = data[:200, :20]  # 200 timesteps, 20 dimensions
        print(f"Using subset: {data_subset.shape}")
        
        # Normalize
        data_norm = (data_subset - np.mean(data_subset, axis=0)) / np.std(data_subset, axis=0)
        
        # Split
        train_size = int(0.8 * len(data_norm))
        train_data = data_norm[:train_size]
        test_data = data_norm[train_size:]
        
        print(f"Train: {train_data.shape}, Test: {test_data.shape}")
        
        # Create forecaster
        log_file = f'minimal_ersst_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
        forecaster = MinimalForecaster(
            input_dim=data_subset.shape[1],
            hidden_dim=32,
            num_layers=2,
            lr=1e-3,
            log_file=log_file
        )
        
        print("Training...")
        forecaster.fit(train_data, epochs=30, batch_size=4, seq_len=15, pred_len=5)
        
        print("Forecasting...")
        input_seq = train_data[-20:]
        forecast_steps = min(10, len(test_data))
        forecasts = forecaster.predict(input_seq, forecast_steps)
        
        # Calculate metrics
        actual = test_data[:forecast_steps]
        mse = np.mean((forecasts - actual) ** 2)
        mae = np.mean(np.abs(forecasts - actual))
        
        results = f"Results - MSE: {mse:.6f}, MAE: {mae:.6f}"
        print(results)
        
        # Log results
        with open(log_file, 'a') as f:
            f.write(f"\n{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {results}\n")
        
        print(f"Results logged to: {log_file}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()