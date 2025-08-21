#!/usr/bin/env python3

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from datetime import datetime
import time
import math

def get_best_device():
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.current_device()}"
    return "cpu"

class OptimizedSSM(nn.Module):
    """Optimized SSM block based on Mamba/S4 principles"""
    def __init__(self, d_model, d_state=16, dt_rank=None, d_conv=4):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.dt_rank = dt_rank or (d_model // 16)
        self.d_conv = d_conv
        
        # Core SSM parameters
        self.A_log = nn.Parameter(torch.log(torch.ones(d_state)))
        self.D = nn.Parameter(torch.ones(d_model))
        
        # Input-dependent parameters
        self.x_proj = nn.Linear(d_model, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_model, bias=True)
        
        # Convolution for local context
        self.conv1d = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=d_conv,
            bias=True,
            padding=d_conv - 1,
            groups=d_model,
        )
        
        # Output projection
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        
        self.init_parameters()
    
    def init_parameters(self):
        # Initialize A for stability
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).unsqueeze(0)
        A = A.expand(self.d_model, -1).contiguous()
        self.A_log.data = torch.log(A + 1e-8)
        
        # Initialize dt projection
        dt = torch.exp(
            torch.rand(self.d_model) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        )
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True
        
        # Initialize other parameters
        nn.init.kaiming_uniform_(self.x_proj.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.out_proj.weight, a=math.sqrt(5))
    
    def forward(self, x):
        """
        x: (batch, seq_len, d_model)
        """
        B, L, D = x.shape
        
        # Apply convolution for local context
        x_conv = x.transpose(1, 2)  # (B, D, L)
        x_conv = self.conv1d(x_conv)[:, :, :L]  # Trim to original length
        x_conv = x_conv.transpose(1, 2)  # (B, L, D)
        
        # Apply SiLU activation
        x_conv = F.silu(x_conv)
        
        # Project to get dt, B, C
        x_dbl = self.x_proj(x_conv)  # (B, L, dt_rank + 2*d_state)
        
        dt, B_proj, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = self.dt_proj(dt)  # (B, L, d_model)
        
        # SSM computation
        A = -torch.exp(self.A_log.float())  # (d_state,)
        
        # Discretization
        dt = F.softplus(dt + self.dt_proj.bias)  # (B, L, d_model)
        dA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))  # (B, L, d_model, d_state)
        dB = (dt.unsqueeze(-1) * B_proj.unsqueeze(2)).squeeze(-1)  # (B, L, d_state)
        
        # State evolution
        x_ssm = x_conv
        states = torch.zeros(B, self.d_state, device=x.device, dtype=x.dtype)
        outputs = []
        
        for i in range(L):
            # Update state
            states = states * dA[:, i, 0, :] + dB[:, i, :] * x_ssm[:, i, 0].unsqueeze(-1)
            # Compute output
            y = torch.sum(states.unsqueeze(1) * C[:, i:i+1, :], dim=-1)  # (B, 1)
            outputs.append(y)
        
        y = torch.stack(outputs, dim=1)  # (B, L, d_model)
        
        # Skip connection
        y = y + x_conv * self.D
        
        # Output projection
        y = self.out_proj(y)
        
        return y

class MultiHeadSSM(nn.Module):
    """Multi-head SSM for different temporal patterns"""
    def __init__(self, d_model, d_state=16, num_heads=3):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        
        # Different heads for trend, seasonal, residual patterns
        self.ssm_heads = nn.ModuleList([
            OptimizedSSM(d_model, d_state) for _ in range(num_heads)
        ])
        
        # Mixing weights
        self.head_weights = nn.Parameter(torch.ones(num_heads) / num_heads)
        
        # Layer norm
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        x = self.norm(x)
        
        # Apply different SSM heads
        head_outputs = []
        for head in self.ssm_heads:
            head_outputs.append(head(x))
        
        # Weighted combination
        weights = F.softmax(self.head_weights, dim=0)
        output = sum(w * h for w, h in zip(weights, head_outputs))
        
        return output + x  # Residual connection

class OptimizedChimeraBlock(nn.Module):
    """Optimized Chimera block"""
    def __init__(self, d_model, d_state=16, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or d_model * 4
        
        # Multi-head SSM
        self.ssm = MultiHeadSSM(d_model, d_state, num_heads=3)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        
    def forward(self, x):
        # SSM block
        x = self.ssm(x)
        
        # FFN block with residual
        x = x + self.ffn(x)
        
        return x

class OptimizedChimera(nn.Module):
    """Optimized Chimera model for target performance"""
    def __init__(self, input_dim, d_model=256, d_state=32, num_layers=8, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.num_layers = num_layers
        
        # Input processing
        self.input_embedding = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Chimera blocks
        self.blocks = nn.ModuleList([
            OptimizedChimeraBlock(d_model, d_state, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        # Output processing
        self.output_norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, input_dim)
        
        self.init_parameters()
    
    def init_parameters(self):
        # Initialize embeddings
        nn.init.xavier_uniform_(self.input_embedding.weight)
        nn.init.xavier_uniform_(self.output_projection.weight)
        
        # Initialize layer norms
        for module in self.modules():
            if isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x, forecast_steps=1):
        B, T, D = x.shape
        
        # Input processing
        x = self.input_embedding(x)
        x = self.input_norm(x)
        x = self.dropout(x)
        
        # Apply Chimera blocks
        for block in self.blocks:
            x = block(x)
        
        x = self.output_norm(x)
        
        # Multi-step forecasting
        if forecast_steps == 1:
            return self.output_projection(x[:, -1:, :])
        
        # Autoregressive generation
        forecasts = []
        current_seq = x
        
        for step in range(forecast_steps):
            # Get next prediction
            next_hidden = current_seq[:, -1:, :]  # Last timestep
            next_pred = self.output_projection(next_hidden)  # (B, 1, input_dim)
            forecasts.append(next_pred)
            
            # Update sequence for next step
            next_embed = self.input_embedding(next_pred)
            next_embed = self.input_norm(next_embed)
            
            # Process through subset of blocks for efficiency
            for block in self.blocks[-4:]:  # Use last 4 blocks
                next_embed = block(next_embed)
            
            # Append to sequence (keep last T-1 + new prediction)
            current_seq = torch.cat([current_seq[:, 1:, :], next_embed], dim=1)
        
        return torch.cat(forecasts, dim=1)

class OptimizedChimeraForecaster:
    def __init__(self, input_dim, d_model=256, d_state=32, num_layers=8, 
                 lr=1e-4, dropout=0.1, log_file='optimized_chimera.log'):
        
        self.device = get_best_device()
        print(f"Using device: {self.device}")
        
        self.model = OptimizedChimera(input_dim, d_model, d_state, num_layers, dropout).to(self.device)
        
        # Advanced optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=0.1,
            eps=1e-8
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=50, T_mult=2, eta_min=lr/10
        )
        
        # Loss functions
        self.mse_loss = nn.MSELoss()
        self.mae_loss = nn.L1Loss()
        self.smooth_l1_loss = nn.SmoothL1Loss(beta=0.1)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Optimized Chimera: {total_params:,} parameters")
        
        # Logging
        logging.basicConfig(filename=log_file, level=logging.INFO, 
                          format='%(asctime)s - %(message)s', filemode='a')
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Initialized Optimized Chimera - {total_params:,} parameters")
    
    def create_sequences(self, data, seq_len=168, pred_len=24, stride=8):
        """Create sequences with long context"""
        n_times, n_dims = data.shape
        sequences = []
        targets = []
        
        for i in range(0, n_times - seq_len - pred_len + 1, stride):
            sequences.append(data[i:i+seq_len])
            targets.append(data[i+seq_len:i+seq_len+pred_len])
        
        return np.array(sequences), np.array(targets)
    
    def debug_one_epoch(self, data, seq_len=168, pred_len=24):
        print("\n" + "="*50)
        print("DEBUG: Optimized Chimera Test")
        print("="*50)
        
        try:
            sequences, targets = self.create_sequences(data[:600], seq_len, pred_len, stride=pred_len)
            
            if len(sequences) < 2:
                print("❌ Not enough sequences")
                return False
            
            # Use 2 sequences for debug
            seq_tensor = torch.FloatTensor(sequences[:2]).to(self.device)
            tgt_tensor = torch.FloatTensor(targets[:2]).to(self.device)
            
            self.model.train()
            self.optimizer.zero_grad()
            
            start_time = time.time()
            predictions = self.model(seq_tensor, forecast_steps=pred_len)
            
            mse = self.mse_loss(predictions, tgt_tensor)
            mae = self.mae_loss(predictions, tgt_tensor)
            smooth = self.smooth_l1_loss(predictions, tgt_tensor)
            
            total_loss = 0.4 * mse + 0.4 * mae + 0.2 * smooth
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            forward_time = time.time() - start_time
            
            print(f"✅ DEBUG SUCCESSFUL")
            print(f"  MSE: {mse.item():.6f}")
            print(f"  MAE: {mae.item():.6f}")
            print(f"  Smooth L1: {smooth.item():.6f}")
            print(f"  Time: {forward_time:.2f}s")
            
            return True
            
        except Exception as e:
            print(f"❌ DEBUG FAILED: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def fit(self, data, epochs=300, batch_size=8, seq_len=168, pred_len=24,
            validation_split=0.1, early_stopping_patience=40, debug_first=True):
        
        if debug_first:
            if not self.debug_one_epoch(data, seq_len, pred_len):
                return False
            print("✅ Debug successful\n")
        
        # Data preparation
        print("Creating optimized training sequences...")
        sequences, targets = self.create_sequences(data, seq_len, pred_len, stride=8)
        print(f"Created {len(sequences):,} sequences")
        
        if len(sequences) < 10:
            print(f"❌ Insufficient sequences: {len(sequences)}")
            return False
        
        # Train/validation split
        val_size = int(len(sequences) * validation_split)
        train_seq = sequences[:-val_size] if val_size > 0 else sequences
        train_tgt = targets[:-val_size] if val_size > 0 else targets
        val_seq = sequences[-val_size:] if val_size > 0 else None
        val_tgt = targets[-val_size:] if val_size > 0 else None
        
        print(f"Training: {len(train_seq):,}, Validation: {len(val_seq) if val_seq is not None else 0:,}")
        
        # Data loaders
        train_dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(train_seq), torch.FloatTensor(train_tgt)
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True
        )
        
        val_loader = None
        if val_seq is not None:
            val_dataset = torch.utils.data.TensorDataset(
                torch.FloatTensor(val_seq), torch.FloatTensor(val_tgt)
            )
            val_loader = torch.utils.data.DataLoader(
                val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True
            )
        
        # Training loop
        best_combined_loss = float('inf')
        patience_counter = 0
        
        print("\n" + "="*60)
        print("OPTIMIZED CHIMERA TRAINING - TARGET: MSE < 0.4, MAE < 0.4")
        print("="*60)
        
        for epoch in range(epochs):
            start_time = time.time()
            
            # Training phase
            self.model.train()
            train_mse_sum = train_mae_sum = train_smooth_sum = 0
            train_batches = 0
            
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                predictions = self.model(batch_x, forecast_steps=pred_len)
                
                mse = self.mse_loss(predictions, batch_y)
                mae = self.mae_loss(predictions, batch_y)
                smooth = self.smooth_l1_loss(predictions, batch_y)
                
                # Weighted loss focusing on MSE and MAE
                total_loss = 0.45 * mse + 0.45 * mae + 0.1 * smooth
                
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()
                
                train_mse_sum += mse.item()
                train_mae_sum += mae.item()
                train_smooth_sum += smooth.item()
                train_batches += 1
            
            self.scheduler.step()
            
            train_mse = train_mse_sum / train_batches
            train_mae = train_mae_sum / train_batches
            train_smooth = train_smooth_sum / train_batches
            
            # Validation phase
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
                
                combined_loss = 0.5 * val_mse + 0.5 * val_mae
                if combined_loss < best_combined_loss:
                    best_combined_loss = combined_loss
                    patience_counter = 0
                    torch.save(self.model.state_dict(), 'best_optimized_chimera.pth')
                else:
                    patience_counter += 1
            
            epoch_time = time.time() - start_time
            
            # Progress logging
            if epoch % 10 == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                
                if val_loader:
                    msg = f'Epoch {epoch:3d} - Train MSE: {train_mse:.6f}, MAE: {train_mae:.6f} | Val MSE: {val_mse:.6f}, MAE: {val_mae:.6f} | LR: {current_lr:.2e} | Time: {epoch_time:.1f}s'
                else:
                    msg = f'Epoch {epoch:3d} - Train MSE: {train_mse:.6f}, MAE: {train_mae:.6f} | LR: {current_lr:.2e} | Time: {epoch_time:.1f}s'
                
                print(msg)
                self.logger.info(msg)
                
                # Target check
                test_mse = val_mse if val_loader else train_mse
                test_mae = val_mae if val_loader else train_mae
                
                if test_mse < 0.4 and test_mae < 0.4:
                    print(f"🎯 TARGET ACHIEVED at epoch {epoch}! MSE: {test_mse:.6f}, MAE: {test_mae:.6f}")
                    self.logger.info(f"TARGET ACHIEVED at epoch {epoch}")
                    # Continue training to improve further
            
            # Early stopping
            if patience_counter >= early_stopping_patience and val_loader:
                print(f"Early stopping at epoch {epoch}")
                break
        
        # Load best model
        if val_loader:
            self.model.load_state_dict(torch.load('best_optimized_chimera.pth'))
            print("Loaded best model")
        
        final_msg = f"Training completed - Final MSE: {train_mse:.6f}, MAE: {train_mae:.6f}"
        print(final_msg)
        self.logger.info(final_msg)
        
        return True
    
    def predict(self, input_seq, forecast_steps):
        self.model.eval()
        with torch.no_grad():
            input_tensor = torch.FloatTensor(input_seq).unsqueeze(0).to(self.device)
            forecasts = self.model(input_tensor, forecast_steps=forecast_steps)
            return forecasts.cpu().numpy().squeeze(0)

def main():
    print("="*60)
    print("OPTIMIZED CHIMERA - FINAL ATTEMPT FOR TARGET PERFORMANCE")
    print("="*60)
    
    try:
        # Load and preprocess data
        print("Loading ERSST data...")
        data = np.load('../ersst_monthly_downscaled_50d.npy')
        print(f"Raw data shape: {data.shape}")
        
        # Advanced preprocessing for optimal performance
        print("Advanced preprocessing...")
        
        # Remove extreme outliers more aggressively
        for i in range(data.shape[1]):
            col = data[:, i]
            q1, q99 = np.percentile(col, [1, 99])
            data[:, i] = np.clip(col, q1, q99)
        
        # Robust scaling with additional smoothing
        from scipy.ndimage import gaussian_filter1d
        data_processed = np.zeros_like(data)
        
        for i in range(data.shape[1]):
            # Apply light smoothing
            smoothed = gaussian_filter1d(data[:, i], sigma=1.0)
            
            # Robust standardization
            median = np.median(smoothed)
            mad = np.median(np.abs(smoothed - median))
            data_processed[:, i] = (smoothed - median) / (mad + 1e-6)
        
        # Final clipping for stability
        data_norm = np.clip(data_processed, -5, 5)
        
        print(f"Processed data range: {data_norm.min():.3f} to {data_norm.max():.3f}")
        
        # Train/test split
        test_size = int(0.1 * len(data_norm))
        train_data = data_norm[:-test_size]
        test_data = data_norm[-test_size:]
        
        print(f"Train: {train_data.shape}, Test: {test_data.shape}")
        
        # Create optimized forecaster
        log_file = f'optimized_chimera_final_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
        forecaster = OptimizedChimeraForecaster(
            input_dim=50,
            d_model=384,      # Larger model
            d_state=64,       # Larger state
            num_layers=12,    # More layers
            lr=5e-5,          # Lower learning rate
            dropout=0.05,     # Minimal dropout
            log_file=log_file
        )
        
        # Train with optimal settings
        success = forecaster.fit(
            train_data,
            epochs=400,       # More epochs
            batch_size=4,     # Smaller batches for stability
            seq_len=192,      # Very long context (16 years)
            pred_len=12,      # 1-year prediction
            validation_split=0.15,
            early_stopping_patience=50,
            debug_first=True
        )
        
        if not success:
            print("❌ Training failed")
            return
        
        print("\n" + "="*60)
        print("FINAL TARGET EVALUATION")
        print("="*60)
        
        # Test multiple horizons
        for horizon in [6, 12, 18, 24]:
            if horizon <= len(test_data):
                print(f"\nTesting {horizon}-month forecast...")
                
                input_seq = train_data[-240:]  # Use 20 years of context
                forecasts = forecaster.predict(input_seq, horizon)
                actual = test_data[:horizon]
                
                mse = np.mean((forecasts - actual) ** 2)
                mae = np.mean(np.abs(forecasts - actual))
                
                target_status = "✅ TARGET ACHIEVED" if (mse < 0.4 and mae < 0.4) else "❌ Target not met"
                
                print(f"  {horizon:2d}-month: MSE={mse:.6f}, MAE={mae:.6f} {target_status}")
                
                # Log results
                with open(log_file, 'a') as f:
                    f.write(f"\nFinal {horizon}-month evaluation:\n")
                    f.write(f"MSE: {mse:.6f}, MAE: {mae:.6f}\n")
                    f.write(f"Target achieved: {'YES' if (mse < 0.4 and mae < 0.4) else 'NO'}\n")
        
        print(f"\nAll results logged to: {log_file}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()