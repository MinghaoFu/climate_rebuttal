import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional
import math
import logging
from datetime import datetime

class CompanionMatrix(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.n = n
        self.last_column = nn.Parameter(torch.randn(n))
        
    def forward(self) -> torch.Tensor:
        device = self.last_column.device
        A = torch.zeros(self.n, self.n, device=device)
        if self.n > 1:
            A[1:, :-1] = torch.eye(self.n - 1, device=device)
        A[:, -1] = self.last_column
        return A

class TwoDSSMCore(nn.Module):
    def __init__(self, d_model: int, d_state: int = 64):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        
        self.A1 = CompanionMatrix(d_state)
        self.A2 = nn.Parameter(torch.randn(d_state, d_state))
        self.A3 = nn.Parameter(torch.randn(d_state))  
        self.A4 = nn.Parameter(torch.randn(d_state))  
        
        self.B1 = nn.Linear(d_model, d_state)
        self.B2 = nn.Linear(d_model, d_state)
        self.C1 = nn.Linear(d_state, d_model)
        self.C2 = nn.Linear(d_state, d_model)
        
        self.delta1 = nn.Parameter(torch.ones(1))
        self.delta2 = nn.Parameter(torch.ones(1))
        
        self._init_states()
        
    def _init_states(self):
        with torch.no_grad():
            self.A2.normal_(0, 0.01)
            self.A3.normal_(0, 0.01)
            self.A4.normal_(0, 0.01)
            # Initialize companion matrix last column
            self.A1.last_column.normal_(0, 0.01)
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, T, D = x.shape
        device = x.device
        
        # Simplified 2D SSM - process time and variate dimensions separately
        h1 = torch.zeros(B, N, self.d_state, device=device)
        h2 = torch.zeros(B, N, self.d_state, device=device)
        
        outputs = []
        
        for t in range(T):
            x_t = x[:, :, t, :]  # (B, N, D)
            
            # Update temporal states (h1)
            h1_new = h1 * 0.9 + self.B1(x_t) * 0.1  # Simple temporal update
            
            # Update variate states (h2) 
            h2_new = torch.zeros_like(h2)
            for v in range(N):
                if v > 0:
                    h2_new[:, v, :] = h2[:, v-1, :] * 0.8 + self.B2(x_t[:, v, :]) * 0.2
                else:
                    h2_new[:, v, :] = self.B2(x_t[:, v, :])
            
            h1, h2 = h1_new, h2_new
            
            # Output
            y_t = self.C1(h1) + self.C2(h2)
            outputs.append(y_t)
        
        return torch.stack(outputs, dim=2)

class SwiGLU(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.W1 = nn.Linear(d_model, d_model)
        self.W2 = nn.Linear(d_model, d_model)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.W1(x)) * self.W2(x)

class ChimeraBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 64):
        super().__init__()
        self.ssm = TwoDSSMCore(d_model, d_state)
        self.norm = nn.LayerNorm(d_model)
        self.activation = SwiGLU(d_model)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.ssm(x)
        x = self.activation(x + residual)
        return x

class TrendModule(nn.Module):
    def __init__(self, d_model: int, d_state: int = 64, num_layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([
            ChimeraBlock(d_model, d_state) for _ in range(num_layers)
        ])
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

class SeasonalModule(nn.Module):
    def __init__(self, d_model: int, d_state: int = 64):
        super().__init__()
        self.ssm_core = TwoDSSMCore(d_model, d_state)
        self.delta_s = nn.Parameter(torch.ones(1))
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        return self.ssm_core(x)

class ClosedLoopDecoder(nn.Module):
    def __init__(self, d_model: int, d_state: int = 64):
        super().__init__()
        self.d_state = d_state
        self.D1 = nn.Linear(d_state, d_model)
        self.D2 = nn.Linear(d_state, d_model)
        
    def forward(self, h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        return self.D1(h1) + self.D2(h2)

class ChimeraModel(nn.Module):
    def __init__(
        self, 
        d_model: int = 64,
        d_state: int = 64,
        num_layers: int = 4,
        forecast_horizon: int = 1
    ):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.forecast_horizon = forecast_horizon
        
        self.input_projection = nn.Linear(1, d_model)
        
        self.trend_modules = nn.ModuleList([
            TrendModule(d_model, d_state, 2) for _ in range(num_layers)
        ])
        self.seasonal_modules = nn.ModuleList([
            SeasonalModule(d_model, d_state) for _ in range(num_layers)
        ])
        
        self.decoder = ClosedLoopDecoder(d_model, d_state)
        self.output_projection = nn.Linear(d_model, 1)
        
    def forward(self, x: torch.Tensor, forecast_steps: Optional[int] = None) -> torch.Tensor:
        if forecast_steps is None:
            forecast_steps = self.forecast_horizon
            
        B, T, D = x.shape
        
        # Project input
        x = self.input_projection(x.unsqueeze(-1))  # (B, T, D, d_model)
        x = x.transpose(1, 2)  # (B, D, T, d_model)
        
        # Apply trend and seasonal decomposition (simplified)
        processed = x
        for l in range(self.num_layers):
            trend_out = self.trend_modules[l](processed)
            seasonal_out = self.seasonal_modules[l](processed)
            processed = trend_out + seasonal_out
        
        # Get last timestep for forecasting
        last_hidden = processed[:, :, -1, :]  # (B, D, d_model)
        
        # Generate forecasts autoregressively 
        forecasts = []
        current_hidden = last_hidden.unsqueeze(2)  # (B, D, 1, d_model)
        
        for step in range(forecast_steps):
            # Simple autoregressive step
            next_out = self.output_projection(current_hidden)  # (B, D, 1, 1)
            forecasts.append(next_out)
            
            # Update hidden state (simple approach)
            next_input = self.input_projection(next_out)
            current_hidden = current_hidden * 0.9 + next_input * 0.1
        
        # Combine forecasts
        forecasts = torch.cat(forecasts, dim=2)  # (B, D, forecast_steps, 1)
        forecasts = forecasts.transpose(1, 2).squeeze(-1)  # (B, forecast_steps, D)
        
        return forecasts

class ChimeraForecaster:
    def __init__(
        self,
        d_model: int = 64,
        d_state: int = 64, 
        num_layers: int = 4,
        learning_rate: float = 1e-3,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        log_file: str = 'chimera_training.log'
    ):
        self.device = device
        self.model = ChimeraModel(d_model, d_state, num_layers).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        self.mae_criterion = nn.L1Loss()
        
        # Setup logging
        logging.basicConfig(
            filename=log_file,
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            filemode='a'
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Initialized ChimeraForecaster with d_model={d_model}, d_state={d_state}, num_layers={num_layers}")
        
    def fit(self, X: np.ndarray, epochs: int = 100, batch_size: int = 32):
        """
        Fit the model on time series data
        Args:
            X: numpy array of shape (n_times, dim)
            epochs: number of training epochs
            batch_size: batch size for training
        """
        n_times, dim = X.shape
        
        sequences = []
        targets = []
        seq_len = min(50, n_times // 2)  
        pred_len = min(10, n_times // 4)  
        
        for i in range(n_times - seq_len - pred_len + 1):
            sequences.append(X[i:i+seq_len])
            targets.append(X[i+seq_len:i+seq_len+pred_len])
        
        sequences = np.array(sequences)
        targets = np.array(targets)
        
        dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(sequences),
            torch.FloatTensor(targets)
        )
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        self.model.train()
        self.logger.info(f"Starting training for {epochs} epochs with batch_size={batch_size}")
        
        for epoch in range(epochs):
            total_mse_loss = 0
            total_mae_loss = 0
            num_batches = 0
            
            for batch_x, batch_y in dataloader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                output = self.model(batch_x, forecast_steps=batch_y.shape[1])
                
                mse_loss = self.criterion(output, batch_y)
                mae_loss = self.mae_criterion(output, batch_y)
                
                mse_loss.backward()
                self.optimizer.step()
                
                total_mse_loss += mse_loss.item()
                total_mae_loss += mae_loss.item()
                num_batches += 1
            
            avg_mse = total_mse_loss / num_batches
            avg_mae = total_mae_loss / num_batches
            
            if epoch % 10 == 0:
                log_msg = f'Epoch {epoch:3d} - MSE: {avg_mse:.6f}, MAE: {avg_mae:.6f}'
                print(log_msg)
                self.logger.info(log_msg)
        
        final_msg = f"Training completed. Final - MSE: {avg_mse:.6f}, MAE: {avg_mae:.6f}"
        print(final_msg)
        self.logger.info(final_msg)
    
    def predict(self, X: np.ndarray, forecast_steps: int) -> np.ndarray:
        """
        Generate forecasts
        Args:
            X: input sequence of shape (seq_len, dim)
            forecast_steps: number of steps to forecast
        Returns:
            forecasts: numpy array of shape (forecast_steps, dim)
        """
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).unsqueeze(0).to(self.device)
            forecasts = self.model(X_tensor, forecast_steps=forecast_steps)
            return forecasts.cpu().numpy().squeeze(0)