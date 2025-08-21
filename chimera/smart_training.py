#!/usr/bin/env python3

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from datetime import datetime
import time
import subprocess
import os

def get_gpu_memory_usage():
    """Get GPU memory usage for all available GPUs"""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total', 
                               '--format=csv,noheader,nounits'], 
                              capture_output=True, text=True)
        
        gpu_info = []
        for line in result.stdout.strip().split('\n'):
            if line:
                parts = line.split(', ')
                gpu_id = int(parts[0])
                memory_used = int(parts[1])
                memory_total = int(parts[2])
                usage_percent = (memory_used / memory_total) * 100
                gpu_info.append({
                    'id': gpu_id,
                    'used': memory_used,
                    'total': memory_total,
                    'usage_percent': usage_percent
                })
        
        return gpu_info
    except:
        return []

def select_best_gpu():
    """Select GPU with lowest memory usage"""
    gpu_info = get_gpu_memory_usage()
    
    if not gpu_info:
        print("No GPU information available, using CUDA default")
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("\nGPU Status:")
    for gpu in gpu_info:
        print(f"  GPU {gpu['id']}: {gpu['used']:,}MB / {gpu['total']:,}MB ({gpu['usage_percent']:.1f}% used)")
    
    # Select GPU with lowest usage
    best_gpu = min(gpu_info, key=lambda x: x['usage_percent'])
    device = f"cuda:{best_gpu['id']}"
    
    print(f"Selected GPU {best_gpu['id']} with {best_gpu['usage_percent']:.1f}% usage")
    
    # Set CUDA device
    os.environ['CUDA_VISIBLE_DEVICES'] = str(best_gpu['id'])
    
    return device

class EfficientSSM(nn.Module):
    """Efficient State Space Model block"""
    def __init__(self, d_model, d_state=32):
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
    def __init__(self, d_model, d_state=32, dropout=0.1):
        super().__init__()
        self.trend_ssm = EfficientSSM(d_model, d_state)
        self.seasonal_ssm = EfficientSSM(d_model, d_state)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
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
        combined = self.dropout(combined)
        output = combined + self.mlp(self.norm2(combined))
        
        return output

class SmartChimera(nn.Module):
    """Smart Chimera model with debug capabilities"""
    def __init__(self, input_dim, d_model=128, d_state=64, num_layers=4, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        
        self.input_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList([
            ChimeraBlock(d_model, d_state, dropout) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, input_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, forecast_steps=1):
        # x: (batch, seq_len, input_dim)
        x = self.input_proj(x)  # (batch, seq_len, d_model)
        x = self.dropout(x)
        
        # Apply Chimera blocks
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        
        # Generate forecasts autoregressively
        last_hidden = x[:, -1:, :]  # (batch, 1, d_model)
        forecasts = []
        
        for _ in range(forecast_steps):
            # Process current hidden state through blocks
            current = last_hidden
            for block in self.blocks:
                current = block(current)
            
            current = self.norm(current)
            
            # Generate prediction
            pred = self.output_proj(current)  # (batch, 1, input_dim)
            forecasts.append(pred)
            
            # Update hidden state (project prediction back to hidden space)
            last_hidden = self.input_proj(pred)
            last_hidden = self.dropout(last_hidden)
        
        return torch.cat(forecasts, dim=1)  # (batch, forecast_steps, input_dim)

class SmartChimeraForecaster:
    def __init__(self, input_dim, d_model=128, d_state=64, num_layers=4, lr=1e-3, 
                 dropout=0.1, log_file='smart_chimera.log'):
        
        # Select best GPU
        self.device = select_best_gpu()
        print(f"Using device: {self.device}")
        
        self.model = SmartChimera(input_dim, d_model, d_state, num_layers, dropout).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=100)
        self.criterion = nn.MSELoss()
        self.mae_criterion = nn.L1Loss()
        
        # Model size info
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Model size: {total_params:,} parameters")
        
        # Setup logging
        logging.basicConfig(
            filename=log_file,
            level=logging.INFO,
            format='%(asctime)s - %(message)s',
            filemode='a'
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Initialized Smart Chimera - {total_params:,} parameters")
        
    def create_sequences(self, data, seq_len=60, pred_len=20, stride=10):
        """Create training sequences with stride for efficiency"""
        n_times, n_dims = data.shape
        sequences = []
        targets = []
        
        for i in range(0, n_times - seq_len - pred_len + 1, stride):
            sequences.append(data[i:i+seq_len])
            targets.append(data[i+seq_len:i+seq_len+pred_len])
        
        return np.array(sequences), np.array(targets)
    
    def debug_training(self, data, seq_len=60, pred_len=20, batch_size=16):
        """Run one epoch of training-evaluation to debug"""
        print("\n" + "="*50)
        print("DEBUGGING: Running one epoch training-evaluation")
        print("="*50)
        
        try:
            # Create small sequences for debug
            print("Creating debug sequences...")
            sequences, targets = self.create_sequences(data[:500], seq_len, pred_len, stride=pred_len)  # Use first 500 samples
            print(f"Debug sequences: {len(sequences)}")
            
            if len(sequences) < 2:
                print("ERROR: Not enough sequences for debug")
                return False
            
            # Split for debug
            train_seq = sequences[:max(1, len(sequences)//2)]
            train_tgt = targets[:max(1, len(targets)//2)]
            val_seq = sequences[len(sequences)//2:]
            val_tgt = targets[len(targets)//2:]
            
            # Convert to tensors
            train_seq = torch.FloatTensor(train_seq).to(self.device)
            train_tgt = torch.FloatTensor(train_tgt).to(self.device)
            val_seq = torch.FloatTensor(val_seq).to(self.device)
            val_tgt = torch.FloatTensor(val_tgt).to(self.device)
            
            # Create dataloaders
            train_dataset = torch.utils.data.TensorDataset(train_seq, train_tgt)
            train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=min(batch_size, len(train_seq)), shuffle=True)
            
            val_dataset = torch.utils.data.TensorDataset(val_seq, val_tgt)
            val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=min(batch_size, len(val_seq)), shuffle=False)
            
            print(f"Debug training batches: {len(train_loader)}")
            print(f"Debug validation batches: {len(val_loader)}")
            
            # Training phase
            self.model.train()
            train_losses = []
            
            print("Testing training phase...")
            for batch_idx, (batch_x, batch_y) in enumerate(train_loader):
                start_time = time.time()
                
                self.optimizer.zero_grad()
                predictions = self.model(batch_x, forecast_steps=pred_len)
                
                mse_loss = self.criterion(predictions, batch_y)
                mae_loss = self.mae_criterion(predictions, batch_y)
                
                mse_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                
                batch_time = time.time() - start_time
                train_losses.append(mse_loss.item())
                
                print(f"  Batch {batch_idx+1}/{len(train_loader)}: MSE={mse_loss.item():.6f}, MAE={mae_loss.item():.6f}, Time={batch_time:.2f}s")
                
                if batch_idx >= 2:  # Test only first 3 batches
                    break
            
            # Validation phase
            self.model.eval()
            val_losses = []
            
            print("Testing validation phase...")
            with torch.no_grad():
                for batch_idx, (val_x, val_y) in enumerate(val_loader):
                    start_time = time.time()
                    
                    val_pred = self.model(val_x, forecast_steps=pred_len)
                    val_mse = self.criterion(val_pred, val_y)
                    val_mae = self.mae_criterion(val_pred, val_y)
                    
                    batch_time = time.time() - start_time
                    val_losses.append(val_mse.item())
                    
                    print(f"  Val Batch {batch_idx+1}/{len(val_loader)}: MSE={val_mse.item():.6f}, MAE={val_mae.item():.6f}, Time={batch_time:.2f}s")
                    
                    if batch_idx >= 2:  # Test only first 3 batches
                        break
            
            avg_train_loss = np.mean(train_losses)
            avg_val_loss = np.mean(val_losses)
            
            print(f"\nDEBUG RESULTS:")
            print(f"  Average train MSE: {avg_train_loss:.6f}")
            print(f"  Average val MSE: {avg_val_loss:.6f}")
            print(f"  Memory allocated: {torch.cuda.memory_allocated(self.device) / 1024**2:.1f} MB")
            print(f"  DEBUG SUCCESSFUL ✓")
            
            self.logger.info(f"Debug successful - Train MSE: {avg_train_loss:.6f}, Val MSE: {avg_val_loss:.6f}")
            return True
            
        except Exception as e:
            print(f"DEBUG FAILED: {e}")
            self.logger.error(f"Debug failed: {e}")
            import traceback
            traceback.print_exc()
            return False
        
    def fit(self, data, epochs=100, batch_size=32, seq_len=60, pred_len=20, 
            validation_split=0.1, early_stopping_patience=10, debug_first=True):
        """Fit model with debug-first approach"""
        
        if debug_first:
            print("Step 1: Running debug training...")
            if not self.debug_training(data, seq_len, pred_len, batch_size):
                print("❌ Debug failed - stopping training")
                return False
            
            print("\n✅ Debug successful - proceeding with full training")
            time.sleep(2)  # Brief pause
        
        print(f"\nStep 2: Full training on data shape: {data.shape}")
        
        # Create sequences
        print("Creating training sequences...")
        sequences, targets = self.create_sequences(data, seq_len, pred_len, stride=pred_len//2)
        print(f"Created {len(sequences):,} sequences")
        
        if len(sequences) == 0:
            print(f"Not enough data for seq_len={seq_len}, pred_len={pred_len}")
            return False
        
        # Train/validation split
        val_size = int(len(sequences) * validation_split)
        train_sequences = sequences[:-val_size] if val_size > 0 else sequences
        train_targets = targets[:-val_size] if val_size > 0 else targets
        val_sequences = sequences[-val_size:] if val_size > 0 else None
        val_targets = targets[-val_size:] if val_size > 0 else None
        
        print(f"Training sequences: {len(train_sequences):,}")
        if val_size > 0:
            print(f"Validation sequences: {len(val_sequences):,}")
        
        # Convert to tensors
        train_sequences = torch.FloatTensor(train_sequences)
        train_targets = torch.FloatTensor(train_targets)
        
        train_dataset = torch.utils.data.TensorDataset(train_sequences, train_targets)
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, 
            num_workers=2, pin_memory=True if 'cuda' in self.device else False
        )
        
        # Validation dataloader
        val_dataloader = None
        if val_size > 0:
            val_sequences = torch.FloatTensor(val_sequences)
            val_targets = torch.FloatTensor(val_targets)
            val_dataset = torch.utils.data.TensorDataset(val_sequences, val_targets)
            val_dataloader = torch.utils.data.DataLoader(
                val_dataset, batch_size=batch_size, shuffle=False,
                num_workers=2, pin_memory=True if 'cuda' in self.device else False
            )
        
        self.logger.info(f"Full training started - {len(train_sequences):,} sequences")
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        print("\n" + "="*50)
        print("FULL TRAINING STARTED")
        print("="*50)
        
        for epoch in range(epochs):
            start_time = time.time()
            
            # Training phase
            self.model.train()
            train_mse_total = 0
            train_mae_total = 0
            num_batches = 0
            
            for batch_x, batch_y in train_dataloader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                predictions = self.model(batch_x, forecast_steps=pred_len)
                
                mse_loss = self.criterion(predictions, batch_y)
                mae_loss = self.mae_criterion(predictions, batch_y)
                
                mse_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                
                train_mse_total += mse_loss.item()
                train_mae_total += mae_loss.item()
                num_batches += 1
            
            self.scheduler.step()
            
            train_mse = train_mse_total / num_batches
            train_mae = train_mae_total / num_batches
            
            # Validation phase
            val_mse = val_mae = 0
            if val_dataloader:
                self.model.eval()
                val_mse_total = val_mae_total = 0
                val_batches = 0
                
                with torch.no_grad():
                    for val_x, val_y in val_dataloader:
                        val_x, val_y = val_x.to(self.device), val_y.to(self.device)
                        val_pred = self.model(val_x, forecast_steps=pred_len)
                        
                        val_mse_total += self.criterion(val_pred, val_y).item()
                        val_mae_total += self.mae_criterion(val_pred, val_y).item()
                        val_batches += 1
                
                val_mse = val_mse_total / val_batches
                val_mae = val_mae_total / val_batches
                
                # Early stopping
                if val_mse < best_val_loss:
                    best_val_loss = val_mse
                    patience_counter = 0
                    # Save best model
                    torch.save(self.model.state_dict(), 'best_smart_chimera_model.pth')
                else:
                    patience_counter += 1
            
            epoch_time = time.time() - start_time
            
            if epoch % 5 == 0:
                if val_dataloader:
                    msg = f'Epoch {epoch:3d} - Train MSE: {train_mse:.6f}, Train MAE: {train_mae:.6f}, Val MSE: {val_mse:.6f}, Val MAE: {val_mae:.6f}, Time: {epoch_time:.1f}s'
                else:
                    msg = f'Epoch {epoch:3d} - Train MSE: {train_mse:.6f}, Train MAE: {train_mae:.6f}, Time: {epoch_time:.1f}s'
                print(msg)
                self.logger.info(msg)
            
            # Early stopping check
            if patience_counter >= early_stopping_patience and val_dataloader:
                print(f"Early stopping at epoch {epoch}")
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
        
        # Load best model if validation was used
        if val_dataloader:
            self.model.load_state_dict(torch.load('best_smart_chimera_model.pth'))
            print("Loaded best model from validation")
        
        final_msg = f"Full training completed - Final Train MSE: {train_mse:.6f}, Train MAE: {train_mae:.6f}"
        if val_dataloader:
            final_msg += f", Best Val MSE: {best_val_loss:.6f}"
        print(final_msg)
        self.logger.info(final_msg)
        
        return True
    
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
        
        # Normalize
        print("Normalizing data...")
        data_mean = np.mean(data, axis=0, keepdims=True)
        data_std = np.std(data, axis=0, keepdims=True) + 1e-8
        data_norm = (data - data_mean) / data_std
        
        print(f"Normalized data range: {data_norm.min():.3f} to {data_norm.max():.3f}")
        
        # Split for final testing
        test_size = int(0.1 * len(data_norm))
        train_data = data_norm[:-test_size]
        test_data = data_norm[-test_size:]
        
        print(f"Train data: {train_data.shape}")
        print(f"Test data: {test_data.shape}")
        
        # Create smart forecaster
        log_file = f'smart_chimera_ersst_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
        forecaster = SmartChimeraForecaster(
            input_dim=data.shape[1],  # 50 dimensions
            d_model=128,
            d_state=64,
            num_layers=4,
            lr=1e-3,
            dropout=0.1,
            log_file=log_file
        )
        
        # Train with debug-first approach
        success = forecaster.fit(
            train_data, 
            epochs=200, 
            batch_size=16,
            seq_len=80,
            pred_len=20,
            validation_split=0.1,
            early_stopping_patience=15,
            debug_first=True
        )
        
        if not success:
            print("❌ Training failed")
            return
        
        print("\n" + "="*50)
        print("GENERATING FINAL FORECASTS")
        print("="*50)
        
        # Generate forecasts
        input_seq = train_data[-100:]
        forecast_steps = min(50, len(test_data))
        
        print(f"Generating {forecast_steps} step forecast...")
        forecasts = forecaster.predict(input_seq, forecast_steps)
        
        # Calculate metrics
        actual = test_data[:forecast_steps]
        mse = np.mean((forecasts - actual) ** 2)
        mae = np.mean(np.abs(forecasts - actual))
        
        results = f"SMART CHIMERA RESULTS - MSE: {mse:.6f}, MAE: {mae:.6f}"
        print(results)
        
        # Log results
        with open(log_file, 'a') as f:
            f.write(f"\n{'='*50}\n")
            f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - FINAL RESULTS\n")
            f.write(f"Dataset: Full ERSST (shape: {data.shape})\n")
            f.write(f"Model: Smart Chimera with GPU selection and debug-first training\n")
            f.write(f"Forecast horizon: {forecast_steps} steps\n")
            f.write(f"Overall MSE: {mse:.6f}\n")
            f.write(f"Overall MAE: {mae:.6f}\n")
            f.write(f"{'='*50}\n")
        
        print(f"\nResults logged to: {log_file}")
        print(f"Model saved as: best_smart_chimera_model.pth")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()