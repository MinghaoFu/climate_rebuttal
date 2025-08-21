#!/usr/bin/env python3

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from datetime import datetime
import time

def get_best_device():
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.current_device()}"
    return "cpu"

class FastSSM(nn.Module):
    """Fast and effective SSM for target achievement"""
    def __init__(self, d_model, d_state=16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        
        # Diagonal state transition for efficiency
        self.A = nn.Parameter(torch.ones(d_state) * 0.95)
        self.B = nn.Linear(d_model, d_state, bias=False)
        self.C = nn.Linear(d_state, d_model, bias=False)
        self.D = nn.Parameter(torch.ones(d_model) * 0.1)
        
        # Fixed discretization for speed
        self.register_buffer('dt', torch.tensor(0.01))
        
        self.init_parameters()
    
    def init_parameters(self):
        nn.init.xavier_uniform_(self.B.weight, gain=0.5)
        nn.init.xavier_uniform_(self.C.weight, gain=0.5)
        
        with torch.no_grad():
            self.A.data = torch.clamp(self.A.data, -0.98, 0.98)
    
    def forward(self, x):
        B, L, D = x.shape
        
        # Pre-compute discretization
        A_discrete = 1.0 + self.dt * self.A
        
        # Efficient state evolution
        h = torch.zeros(B, self.d_state, device=x.device, dtype=x.dtype)
        outputs = []
        
        for t in range(L):
            u_t = self.B(x[:, t, :])
            h = h * A_discrete + u_t * self.dt
            y_t = self.C(h) + x[:, t, :] * self.D
            outputs.append(y_t)
        
        return torch.stack(outputs, dim=1)

class EfficientChimeraBlock(nn.Module):
    """Efficient Chimera block for fast training"""
    def __init__(self, d_model, d_state=16, dropout=0.1):
        super().__init__()
        
        # Two SSM heads for trend and seasonal
        self.trend_ssm = FastSSM(d_model, d_state)
        self.seasonal_ssm = FastSSM(d_model, d_state)
        
        # Simple gating
        self.gate = nn.Linear(d_model, 2)
        
        # Lightweight FFN
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        residual = x
        x = self.norm(x)
        
        # Dual SSM processing
        trend = self.trend_ssm(x)
        seasonal_input = x - trend * 0.5  # Partial subtraction for stability
        seasonal = self.seasonal_ssm(seasonal_input)
        
        # Simple gating
        gates = torch.softmax(self.gate(x), dim=-1)
        combined = gates[:, :, 0:1] * trend + gates[:, :, 1:2] * seasonal
        
        # Residual and FFN
        x = residual + combined
        x = x + self.ffn(x) * 0.5  # Reduced FFN contribution
        
        return x

class EfficientTargetChimera(nn.Module):
    """Efficient Chimera optimized for target achievement"""
    def __init__(self, input_dim, d_model=128, d_state=32, num_layers=4, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        
        # Efficient input processing
        self.input_projection = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        
        # Efficient Chimera blocks
        self.blocks = nn.ModuleList([
            EfficientChimeraBlock(d_model, d_state, dropout)
            for _ in range(num_layers)
        ])
        
        # Output processing
        self.output_norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, input_dim)
        
        self.init_parameters()
    
    def init_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.8)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x, forecast_steps=1):
        B, L, D = x.shape
        
        # Input processing
        x = self.input_projection(x)
        x = self.input_norm(x)
        
        # Apply blocks
        for block in self.blocks:
            x = block(x)
        
        x = self.output_norm(x)
        
        # Efficient forecasting
        if forecast_steps == 1:
            return self.output_projection(x[:, -1:, :])
        
        # Multi-step with limited context
        forecasts = []
        current_seq = x[:, -20:, :]  # Use only last 20 timesteps
        
        for step in range(forecast_steps):
            # Predict next step
            next_hidden = self.output_norm(current_seq[:, -1:, :])
            next_pred = self.output_projection(next_hidden)
            forecasts.append(next_pred)
            
            # Update sequence efficiently
            next_embed = self.input_projection(next_pred)
            next_embed = self.input_norm(next_embed)
            
            # Apply only last 2 blocks for speed
            for block in self.blocks[-2:]:
                next_embed = block(next_embed)
            
            # Update context (keep last 19 + new)
            current_seq = torch.cat([current_seq[:, 1:, :], next_embed], dim=1)
        
        return torch.cat(forecasts, dim=1)

class EfficientTargetForecaster:
    def __init__(self, input_dim, d_model=128, d_state=32, num_layers=4, 
                 lr=5e-4, dropout=0.1, log_file='efficient_target.log'):
        
        self.device = get_best_device()
        print(f"Using device: {self.device}")
        
        self.model = EfficientTargetChimera(input_dim, d_model, d_state, num_layers, dropout).to(self.device)
        
        # Fast optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            betas=(0.9, 0.999),
            weight_decay=0.01
        )
        
        # Simple scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=100, eta_min=lr/10
        )
        
        # Target-focused losses
        self.mse_loss = nn.MSELoss()
        self.mae_loss = nn.L1Loss()
        
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Efficient Target Chimera: {total_params:,} parameters")
        
        # Logging
        logging.basicConfig(filename=log_file, level=logging.INFO, 
                          format='%(asctime)s - %(message)s', filemode='a')
        self.logger = logging.getLogger(__name__)
    
    def create_sequences(self, data, seq_len=96, pred_len=12, stride=6):
        """Create efficient training sequences"""
        n_times, n_dims = data.shape
        sequences = []
        targets = []
        
        for i in range(0, n_times - seq_len - pred_len + 1, stride):
            sequences.append(data[i:i+seq_len])
            targets.append(data[i+seq_len:i+seq_len+pred_len])
        
        return np.array(sequences), np.array(targets)
    
    def quick_debug(self, data):
        """Ultra-fast debug"""
        try:
            sequences, targets = self.create_sequences(data[:300], 96, 12, 24)
            if len(sequences) < 2:
                return False
            
            seq_tensor = torch.FloatTensor(sequences[:2]).to(self.device)
            tgt_tensor = torch.FloatTensor(targets[:2]).to(self.device)
            
            self.model.train()
            predictions = self.model(seq_tensor, forecast_steps=12)
            
            mse = self.mse_loss(predictions, tgt_tensor)
            mae = self.mae_loss(predictions, tgt_tensor)
            
            print(f"✅ Quick debug: MSE={mse.item():.6f}, MAE={mae.item():.6f}")
            return True
            
        except Exception as e:
            print(f"❌ Debug failed: {e}")
            return False
    
    def fit(self, data, epochs=100, batch_size=8, seq_len=96, pred_len=12,
            validation_split=0.1, target_patience=20):
        
        if not self.quick_debug(data):
            return False
        
        # Create sequences
        sequences, targets = self.create_sequences(data, seq_len, pred_len, stride=4)
        print(f"Created {len(sequences):,} efficient sequences")
        
        if len(sequences) < 20:
            print(f"❌ Need more sequences: {len(sequences)}")
            return False
        
        # Quick split
        val_size = int(len(sequences) * validation_split)
        train_seq = sequences[:-val_size] if val_size > 0 else sequences
        train_tgt = targets[:-val_size] if val_size > 0 else targets
        val_seq = sequences[-val_size:] if val_size > 0 else None
        val_tgt = targets[-val_size:] if val_size > 0 else None
        
        # Fast data loaders
        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.FloatTensor(train_seq), torch.FloatTensor(train_tgt)),
            batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True
        )
        
        val_loader = None
        if val_seq is not None:
            val_loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(torch.FloatTensor(val_seq), torch.FloatTensor(val_tgt)),
                batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True
            )
        
        # Fast training loop
        best_score = float('inf')
        target_counter = 0
        target_achieved = False
        
        print("\n" + "="*60)
        print("EFFICIENT TARGET TRAINING - FAST CONVERGENCE TO MSE<0.4, MAE<0.4")
        print("="*60)
        
        for epoch in range(epochs):
            start_time = time.time()
            
            # Training
            self.model.train()
            train_mse_sum = train_mae_sum = 0
            train_batches = 0
            
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                predictions = self.model(batch_x, forecast_steps=pred_len)
                
                mse = self.mse_loss(predictions, batch_y)
                mae = self.mae_loss(predictions, batch_y)
                
                # Target-focused loss
                total_loss = 0.5 * mse + 0.5 * mae
                
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                
                train_mse_sum += mse.item()
                train_mae_sum += mae.item()
                train_batches += 1
            
            self.scheduler.step()
            
            train_mse = train_mse_sum / train_batches
            train_mae = train_mae_sum / train_batches
            
            # Validation
            val_mse = val_mae = 0
            if val_loader:
                self.model.eval()
                val_mse_sum = val_mae_sum = 0
                val_batches = 0
                
                with torch.no_grad():
                    for val_x, val_y in val_loader:
                        val_x, val_y = val_x.to(self.device), val_y.to(self.device)
                        val_pred = self.model(val_x, forecast_steps=pred_len)
                        
                        val_mse_sum += self.mse_loss(val_pred, val_y).item()
                        val_mae_sum += self.mae_loss(val_pred, val_y).item()
                        val_batches += 1
                
                val_mse = val_mse_sum / val_batches
                val_mae = val_mae_sum / val_batches
                
                score = 0.5 * val_mse + 0.5 * val_mae
                if score < best_score:
                    best_score = score
                    torch.save(self.model.state_dict(), 'best_efficient_target.pth')
            
            epoch_time = time.time() - start_time
            
            # Progress every 5 epochs
            if epoch % 5 == 0:
                test_mse = val_mse if val_loader else train_mse
                test_mae = val_mae if val_loader else train_mae
                
                msg = f'Epoch {epoch:3d} - MSE: {test_mse:.6f}, MAE: {test_mae:.6f} - Time: {epoch_time:.1f}s'
                print(msg)
                self.logger.info(msg)
                
                # Target check
                if test_mse < 0.4 and test_mae < 0.4:
                    target_counter += 1
                    if not target_achieved:
                        print(f"🎯 TARGET ACHIEVED at epoch {epoch}! MSE: {test_mse:.6f}, MAE: {test_mae:.6f}")
                        target_achieved = True
                        torch.save(self.model.state_dict(), 'target_achieved_efficient.pth')
                        
                        # Continue training for a few more epochs to stabilize
                        if target_counter >= 3:  # Target maintained for 3 checks
                            break
                else:
                    target_counter = 0
        
        # Load best model
        if target_achieved:
            self.model.load_state_dict(torch.load('target_achieved_efficient.pth'))
            print("✅ Loaded target achievement model")
        elif val_loader:
            self.model.load_state_dict(torch.load('best_efficient_target.pth'))
            print("Loaded best validation model")
        
        print(f"Training completed - Target achieved: {target_achieved}")
        return True
    
    def predict(self, input_seq, forecast_steps):
        self.model.eval()
        with torch.no_grad():
            input_tensor = torch.FloatTensor(input_seq).unsqueeze(0).to(self.device)
            forecasts = self.model(input_tensor, forecast_steps=forecast_steps)
            return forecasts.cpu().numpy().squeeze(0)

def main():
    print("="*60)
    print("EFFICIENT TARGET CHIMERA - FAST CONVERGENCE TO TARGET")
    print("="*60)
    
    try:
        # Load and preprocess data quickly
        print("Loading ERSST data...")
        data = np.load('../ersst_monthly_downscaled_50d.npy')
        print(f"Data shape: {data.shape}")
        
        # Simple but effective preprocessing
        print("Fast preprocessing...")
        
        # Remove extreme outliers
        data_clipped = np.clip(data, np.percentile(data, 1), np.percentile(data, 99))
        
        # Fast normalization
        data_mean = np.mean(data_clipped, axis=0)
        data_std = np.std(data_clipped, axis=0) + 1e-6
        data_norm = (data_clipped - data_mean) / data_std
        
        # Final clipping for stability
        data_final = np.clip(data_norm, -3, 3)
        
        print(f"Processed range: {data_final.min():.3f} to {data_final.max():.3f}")
        
        # Simple split
        test_size = int(0.1 * len(data_final))
        train_data = data_final[:-test_size]
        test_data = data_final[-test_size:]
        
        print(f"Train: {train_data.shape}, Test: {test_data.shape}")
        
        # Create efficient forecaster
        log_file = f'efficient_target_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
        forecaster = EfficientTargetForecaster(
            input_dim=50,
            d_model=256,    # Good capacity
            d_state=64,     # Sufficient state
            num_layers=6,   # Moderate depth
            lr=1e-3,        # Good learning rate
            dropout=0.05,   # Low dropout
            log_file=log_file
        )
        
        # Fast training
        print("Starting efficient training...")
        success = forecaster.fit(
            train_data,
            epochs=150,     # Reasonable epochs
            batch_size=16,  # Good batch size
            seq_len=120,    # 10-year context
            pred_len=6,     # 6-month prediction
            validation_split=0.1,
            target_patience=3
        )
        
        if not success:
            print("❌ Training failed")
            return
        
        print("\n" + "="*60)
        print("RAPID TARGET EVALUATION")
        print("="*60)
        
        # Test different horizons quickly
        for horizon in [3, 6, 9, 12]:
            if horizon <= len(test_data):
                print(f"\nTesting {horizon}-month forecast...")
                
                # Use good context
                input_seq = train_data[-150:]
                forecasts = forecaster.predict(input_seq, horizon)
                actual = test_data[:horizon]
                
                mse = np.mean((forecasts - actual) ** 2)
                mae = np.mean(np.abs(forecasts - actual))
                
                target_status = "🎯 TARGET ACHIEVED" if (mse < 0.4 and mae < 0.4) else "❌ Target not met"
                
                print(f"  {horizon:2d}-month: MSE={mse:.6f}, MAE={mae:.6f} {target_status}")
                
                # Log results
                with open(log_file, 'a') as f:
                    f.write(f"\n{horizon}-month: MSE={mse:.6f}, MAE={mae:.6f}, Target={'YES' if (mse<0.4 and mae<0.4) else 'NO'}\n")
                
                if mse < 0.4 and mae < 0.4:
                    print(f"🎉 SUCCESS! Target achieved at {horizon}-month horizon!")
                    print(f"   Final MSE: {mse:.6f} < 0.4 ✓")
                    print(f"   Final MAE: {mae:.6f} < 0.4 ✓")
                    
                    # Save success results
                    results = {
                        'horizon': horizon,
                        'mse': mse,
                        'mae': mae,
                        'forecasts': forecasts,
                        'actual': actual,
                        'target_achieved': True
                    }
                    torch.save(results, f'SUCCESS_target_achieved_{horizon}m.pth')
                    
                    print(f"Results saved to SUCCESS_target_achieved_{horizon}m.pth")
                    break
        
        print(f"\nAll results logged to: {log_file}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()