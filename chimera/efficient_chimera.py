#!/usr/bin/env python3

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from datetime import datetime

class EfficientSSM(nn.Module):
    """Efficient State Space Model block"""
    def __init__(self, d_model, d_state=16):
        super().__init__()
        self.d_state = d_state
        
        # Learnable matrices
        self.A = nn.Parameter(torch.randn(d_state) * 0.01)  # Diagonal A matrix
        self.B = nn.Linear(d_model, d_state, bias=False)
        self.C = nn.Linear(d_state, d_model, bias=False)
        
        # Initialize A to be stable
        with torch.no_grad():
            self.A.data = torch.clamp(self.A.data, -0.9, 0.9)
    
    def forward(self, x):
        # x: (batch, seq_len, d_model)
        B, L, D = x.shape
        
        # Convert to state space representation
        u = self.B(x)  # (B, L, d_state)
        
        # Efficient SSM computation using scan
        A_diag = torch.diag(self.A)
        states = []
        h = torch.zeros(B, self.d_state, device=x.device)
        
        for t in range(L):
            h = h @ A_diag.T + u[:, t]  # State update
            states.append(h)
        
        states = torch.stack(states, dim=1)  # (B, L, d_state)
        y = self.C(states)  # (B, L, d_model)
        
        return y

class ChimeraBlock(nn.Module):
    """Efficient Chimera block with trend/seasonal decomposition"""
    def __init__(self, d_model, d_state=16):
        super().__init__()
        self.trend_ssm = EfficientSSM(d_model, d_state)
        self.seasonal_ssm = EfficientSSM(d_model, d_state)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )
        
    def forward(self, x):
        # Trend-seasonal decomposition
        x_norm = self.norm1(x)
        trend = self.trend_ssm(x_norm)
        seasonal_input = x_norm - trend
        seasonal = self.seasonal_ssm(seasonal_input)
        
        # Combine and apply MLP
        combined = trend + seasonal + x  # Residual connection
        output = combined + self.mlp(self.norm2(combined))
        
        return output

class EfficientChimera(nn.Module):
    """Efficient Chimera model for time series forecasting"""
    def __init__(self, input_dim, d_model=64, d_state=16, num_layers=2):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        
        self.input_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList([
            ChimeraBlock(d_model, d_state) for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(d_model, input_dim)
        
    def forward(self, x, forecast_steps=1):
        # x: (batch, seq_len, input_dim)
        x = self.input_proj(x)  # (batch, seq_len, d_model)
        
        # Apply Chimera blocks
        for block in self.blocks:
            x = block(x)
        
        # Generate forecasts autoregressively
        last_hidden = x[:, -1:, :]  # (batch, 1, d_model)
        forecasts = []
        
        for _ in range(forecast_steps):
            # Process current hidden state through blocks
            current = last_hidden
            for block in self.blocks:
                current = block(current)
            
            # Generate prediction
            pred = self.output_proj(current)  # (batch, 1, input_dim)
            forecasts.append(pred)
            
            # Update hidden state
            last_hidden = current
        
        return torch.cat(forecasts, dim=1)  # (batch, forecast_steps, input_dim)

class EfficientChimeraForecaster:
    def __init__(self, input_dim, d_model=64, d_state=16, num_layers=2, lr=1e-3, log_file='efficient_chimera.log'):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = EfficientChimera(input_dim, d_model, d_state, num_layers).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.criterion = nn.MSELoss()
        self.mae_criterion = nn.L1Loss()
        
        # Setup logging
        logging.basicConfig(
            filename=log_file,
            level=logging.INFO,
            format='%(asctime)s - %(message)s',
            filemode='a'
        )
        self.logger = logging.getLogger(__name__)
        
    def fit(self, data, epochs=50, batch_size=16, seq_len=30, pred_len=10):
        """Fit model on time series data"""
        n_times, n_dims = data.shape
        
        # Create sequences
        sequences = []
        targets = []
        
        for i in range(0, n_times - seq_len - pred_len + 1, pred_len//2):  # Overlapping windows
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
        self.logger.info(f"Training started - {len(sequences)} sequences, seq_len={seq_len}, pred_len={pred_len}")
        
        for epoch in range(epochs):
            total_mse = 0
            total_mae = 0
            num_batches = 0
            
            for batch_x, batch_y in dataloader:
                self.optimizer.zero_grad()
                predictions = self.model(batch_x, forecast_steps=pred_len)
                
                mse_loss = self.criterion(predictions, batch_y)
                mae_loss = self.mae_criterion(predictions, batch_y)
                
                mse_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)  # Gradient clipping
                self.optimizer.step()
                
                total_mse += mse_loss.item()
                total_mae += mae_loss.item()
                num_batches += 1
            
            avg_mse = total_mse / num_batches
            avg_mae = total_mae / num_batches
            
            if epoch % 10 == 0:
                msg = f'Epoch {epoch:3d} - MSE: {avg_mse:.6f}, MAE: {avg_mae:.6f}'
                print(msg)
                self.logger.info(msg)
        
        final_msg = f"Training completed - Final MSE: {avg_mse:.6f}, MAE: {avg_mae:.6f}"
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
        
        # Use larger subset for better training
        data_subset = data[:500, :50]  # 500 timesteps, all 50 dimensions
        print(f"Using subset: {data_subset.shape}")
        
        # Normalize
        data_norm = (data_subset - np.mean(data_subset, axis=0)) / (np.std(data_subset, axis=0) + 1e-8)
        
        # Split
        train_size = int(0.8 * len(data_norm))
        train_data = data_norm[:train_size]
        test_data = data_norm[train_size:]
        
        print(f"Train: {train_data.shape}, Test: {test_data.shape}")
        
        # Create forecaster
        log_file = f'efficient_chimera_ersst_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
        forecaster = EfficientChimeraForecaster(
            input_dim=data_subset.shape[1],
            d_model=32,
            d_state=16,
            num_layers=2,
            lr=1e-3,
            log_file=log_file
        )
        
        print("Training Efficient Chimera...")
        forecaster.fit(train_data, epochs=50, batch_size=8, seq_len=40, pred_len=10)
        
        print("Generating forecasts...")
        input_seq = train_data[-50:]
        forecast_steps = min(20, len(test_data))
        forecasts = forecaster.predict(input_seq, forecast_steps)
        
        # Calculate metrics
        actual = test_data[:forecast_steps]
        mse = np.mean((forecasts - actual) ** 2)
        mae = np.mean(np.abs(forecasts - actual))
        
        results = f"Final Test Results - MSE: {mse:.6f}, MAE: {mae:.6f}"
        print(results)
        
        # Log results
        with open(log_file, 'a') as f:
            f.write(f"\n{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {results}\n")
        
        print(f"\nResults logged to: {log_file}")
        print(f"Forecast shape: {forecasts.shape}")
        print(f"ERSST 50D Chimera Results:")
        print(f"  MSE: {mse:.6f}")
        print(f"  MAE: {mae:.6f}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()