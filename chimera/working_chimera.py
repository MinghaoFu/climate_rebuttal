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
    """Get the best available device"""
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.current_device()}"
    return "cpu"

class Simplified2DSSM(nn.Module):
    """Simplified but effective 2D SSM implementation"""
    def __init__(self, d_model, d_state=64):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        
        # Learnable state transition matrices (diagonal for efficiency)
        self.A_temporal = nn.Parameter(torch.ones(d_state) * 0.9)  # Temporal dynamics
        self.A_variate = nn.Parameter(torch.ones(d_state) * 0.8)   # Cross-variate dynamics
        
        # Input projection matrices
        self.B_temporal = nn.Linear(d_model, d_state, bias=False)
        self.B_variate = nn.Linear(d_model, d_state, bias=False)
        
        # Output projection matrices
        self.C_temporal = nn.Linear(d_state, d_model, bias=False)
        self.C_variate = nn.Linear(d_state, d_model, bias=False)
        
        # Learnable discretization parameters
        self.dt_temporal = nn.Parameter(torch.ones(1) * 0.01)
        self.dt_variate = nn.Parameter(torch.ones(1) * 0.01)
        
        self._init_parameters()
        
    def _init_parameters(self):
        """Initialize parameters"""
        with torch.no_grad():
            # Ensure stability
            self.A_temporal.data = torch.clamp(self.A_temporal.data, -0.99, 0.99)
            self.A_variate.data = torch.clamp(self.A_variate.data, -0.99, 0.99)
            
            # Initialize linear layers
            nn.init.xavier_uniform_(self.B_temporal.weight)
            nn.init.xavier_uniform_(self.B_variate.weight)
            nn.init.xavier_uniform_(self.C_temporal.weight)
            nn.init.xavier_uniform_(self.C_variate.weight)
    
    def forward(self, x):
        """
        Forward pass
        x: (batch, seq_len, d_model) for single variate time series
        """
        B, T, D = x.shape
        device = x.device
        
        # Initialize hidden states
        h_temporal = torch.zeros(B, self.d_state, device=device)
        h_variate = torch.zeros(B, self.d_state, device=device)
        
        outputs = []
        
        # Discretization
        dt_t = torch.sigmoid(self.dt_temporal) * 0.1  # Clamp to [0, 0.1]
        dt_v = torch.sigmoid(self.dt_variate) * 0.1
        
        A_t_discrete = 1.0 + dt_t * self.A_temporal
        A_v_discrete = 1.0 + dt_v * self.A_variate
        
        for t in range(T):
            x_t = x[:, t, :]  # (B, D)
            
            # Input projections
            u_temporal = self.B_temporal(x_t)  # (B, d_state)
            u_variate = self.B_variate(x_t)    # (B, d_state)
            
            # State updates with 2D dependencies
            h_temporal_new = h_temporal * A_t_discrete + u_temporal * dt_t
            h_variate_new = h_variate * A_v_discrete + h_temporal * 0.1 + u_variate * dt_v
            
            h_temporal, h_variate = h_temporal_new, h_variate_new
            
            # Output
            y_temporal = self.C_temporal(h_temporal)  # (B, d_model)
            y_variate = self.C_variate(h_variate)     # (B, d_model)
            y_t = y_temporal + y_variate              # Combined output
            
            outputs.append(y_t)
        
        return torch.stack(outputs, dim=1)  # (B, T, d_model)

class ChimeraHead(nn.Module):
    """Chimera head for trend/seasonal/residual modeling"""
    def __init__(self, d_model, d_state=64, head_type="trend"):
        super().__init__()
        self.head_type = head_type
        self.ssm = Simplified2DSSM(d_model, d_state)
        self.norm = nn.LayerNorm(d_model)
        
        # Head-specific configurations
        if head_type == "trend":
            self.ssm.dt_temporal.data.fill_(0.05)  # Slower for trends
        elif head_type == "seasonal":
            self.ssm.dt_temporal.data.fill_(0.01)  # Faster for seasonal
        else:  # residual
            self.ssm.dt_temporal.data.fill_(0.02)  # Medium for residual
            
    def forward(self, x):
        x = self.norm(x)
        return self.ssm(x)

class WorkingChimera(nn.Module):
    """Working Chimera implementation focused on performance"""
    def __init__(self, input_dim, d_model=128, d_state=64, num_layers=4, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.num_layers = num_layers
        
        # Input processing
        self.input_projection = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Multi-layer Chimera blocks
        self.blocks = nn.ModuleList()
        for i in range(num_layers):
            block = nn.ModuleDict({
                'trend_head': ChimeraHead(d_model, d_state, "trend"),
                'seasonal_head': ChimeraHead(d_model, d_state, "seasonal"),
                'residual_head': ChimeraHead(d_model, d_state, "residual"),
                'gate': nn.Linear(d_model, 3),
                'norm': nn.LayerNorm(d_model),
                'mlp': nn.Sequential(
                    nn.Linear(d_model, d_model * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model * 2, d_model),
                )
            })
            self.blocks.append(block)
        
        # Output processing
        self.output_norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, input_dim)
        
        self._init_parameters()
        
    def _init_parameters(self):
        """Initialize parameters"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
                
    def forward(self, x, forecast_steps=1):
        """
        Forward pass
        x: (batch, seq_len, input_dim)
        """
        B, T, D = x.shape
        
        # Input processing
        x = self.input_projection(x)  # (B, T, d_model)
        x = self.input_norm(x)
        x = self.dropout(x)
        
        # Process through Chimera blocks
        for block in self.blocks:
            residual = x
            
            # Three-headed processing
            trend = block['trend_head'](x)
            seasonal_input = x - trend
            seasonal = block['seasonal_head'](seasonal_input)
            residual_input = seasonal_input - seasonal
            residual_out = block['residual_head'](residual_input)
            
            # Gating mechanism
            gates = torch.softmax(block['gate'](x), dim=-1)  # (B, T, 3)
            
            # Combine heads with gating
            combined = (gates[:, :, 0:1] * trend + 
                       gates[:, :, 1:2] * seasonal + 
                       gates[:, :, 2:3] * residual_out)
            
            # Add residual and apply MLP
            x = block['norm'](combined + residual)
            x = x + block['mlp'](x)
        
        # For forecasting, use autoregressive generation
        x = self.output_norm(x)
        
        if forecast_steps == 1:
            # Single step prediction
            return self.output_projection(x[:, -1:, :])
        
        # Multi-step forecasting
        forecasts = []
        current_input = x[:, -1:, :]  # Last hidden state
        
        for step in range(forecast_steps):
            # Generate next prediction
            pred_raw = self.output_projection(current_input)  # (B, 1, input_dim)
            forecasts.append(pred_raw)
            
            # Update input for next step (teacher forcing style)
            next_input = self.input_projection(pred_raw)
            next_input = self.input_norm(next_input)
            
            # Process through a few blocks for next step
            for i, block in enumerate(self.blocks[-2:]):  # Use last 2 blocks
                trend = block['trend_head'](next_input)
                seasonal = block['seasonal_head'](next_input - trend)
                residual_out = block['residual_head'](next_input - trend - seasonal)
                
                gates = torch.softmax(block['gate'](next_input), dim=-1)
                combined = (gates[:, :, 0:1] * trend + 
                           gates[:, :, 1:2] * seasonal + 
                           gates[:, :, 2:3] * residual_out)
                
                next_input = block['norm'](combined + next_input)
                next_input = next_input + block['mlp'](next_input) * 0.5  # Reduced MLP influence
            
            current_input = self.dropout(next_input) * 0.9 + current_input * 0.1  # EMA update
        
        return torch.cat(forecasts, dim=1)  # (B, forecast_steps, input_dim)

class WorkingChimeraForecaster:
    def __init__(self, input_dim, d_model=128, d_state=64, num_layers=4, 
                 lr=1e-3, dropout=0.1, log_file='working_chimera.log'):
        
        self.device = get_best_device()
        print(f"Using device: {self.device}")
        
        # Model
        self.model = WorkingChimera(input_dim, d_model, d_state, num_layers, dropout).to(self.device)
        
        # Optimizer with better settings for climate data
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=lr, 
            weight_decay=1e-5,
            betas=(0.9, 0.95)  # Better for time series
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer, 
            max_lr=lr * 3,
            epochs=200,
            steps_per_epoch=100,  # Will be updated
            pct_start=0.1
        )
        
        # Loss functions
        self.mse_criterion = nn.MSELoss()
        self.mae_criterion = nn.L1Loss()
        self.huber_criterion = nn.HuberLoss(delta=0.1)
        
        # Model info
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Working Chimera model size: {total_params:,} parameters")
        
        # Setup logging
        logging.basicConfig(
            filename=log_file,
            level=logging.INFO,
            format='%(asctime)s - %(message)s',
            filemode='a'
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Initialized Working Chimera - {total_params:,} parameters")
        
    def create_sequences(self, data, seq_len=96, pred_len=24, stride=12):
        """Create training sequences"""
        n_times, n_dims = data.shape
        sequences = []
        targets = []
        
        for i in range(0, n_times - seq_len - pred_len + 1, stride):
            sequences.append(data[i:i+seq_len])
            targets.append(data[i+seq_len:i+seq_len+pred_len])
        
        return np.array(sequences), np.array(targets)
    
    def debug_one_epoch(self, data, seq_len=96, pred_len=24, batch_size=8):
        """Debug with one epoch"""
        print("\n" + "="*50)
        print("DEBUG: Testing model with one epoch")
        print("="*50)
        
        try:
            # Create debug data
            debug_data = data[:500]
            sequences, targets = self.create_sequences(debug_data, seq_len, pred_len, stride=pred_len)
            
            if len(sequences) < 4:
                print("❌ Not enough sequences for debug")
                return False
                
            print(f"Debug sequences: {len(sequences)}")
            
            # Use small batch
            sequences = torch.FloatTensor(sequences[:4]).to(self.device)
            targets = torch.FloatTensor(targets[:4]).to(self.device)
            
            # Test forward pass
            self.model.train()
            self.optimizer.zero_grad()
            
            start_time = time.time()
            predictions = self.model(sequences, forecast_steps=pred_len)
            
            # Loss computation
            mse_loss = self.mse_criterion(predictions, targets)
            mae_loss = self.mae_criterion(predictions, targets)
            huber_loss = self.huber_criterion(predictions, targets)
            
            # Combined loss
            total_loss = 0.4 * mse_loss + 0.4 * mae_loss + 0.2 * huber_loss
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            forward_time = time.time() - start_time
            
            print(f"✅ DEBUG SUCCESSFUL")
            print(f"  MSE: {mse_loss.item():.6f}")
            print(f"  MAE: {mae_loss.item():.6f}")
            print(f"  Huber: {huber_loss.item():.6f}")
            print(f"  Total: {total_loss.item():.6f}")
            print(f"  Time: {forward_time:.2f}s")
            print(f"  Memory: {torch.cuda.memory_allocated(self.device) / 1024**2:.1f} MB")
            
            return True
            
        except Exception as e:
            print(f"❌ DEBUG FAILED: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def fit(self, data, epochs=200, batch_size=16, seq_len=96, pred_len=24, 
            validation_split=0.1, early_stopping_patience=25, debug_first=True):
        """Train the model"""
        
        if debug_first:
            if not self.debug_one_epoch(data, seq_len, pred_len, batch_size):
                print("❌ Debug failed")
                return False
            print("✅ Debug successful - proceeding with training\n")
        
        # Create sequences
        print("Creating training sequences...")
        sequences, targets = self.create_sequences(data, seq_len, pred_len, stride=pred_len//4)
        print(f"Created {len(sequences):,} sequences")
        
        if len(sequences) < 20:
            print(f"❌ Not enough sequences: {len(sequences)}")
            return False
        
        # Data split
        val_size = int(len(sequences) * validation_split)
        train_seq = sequences[:-val_size] if val_size > 0 else sequences
        train_tgt = targets[:-val_size] if val_size > 0 else targets
        val_seq = sequences[-val_size:] if val_size > 0 else None
        val_tgt = targets[-val_size:] if val_size > 0 else None
        
        print(f"Training sequences: {len(train_seq):,}")
        if val_size > 0:
            print(f"Validation sequences: {len(val_seq):,}")
        
        # Data loaders
        train_dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(train_seq), 
            torch.FloatTensor(train_tgt)
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=2, pin_memory=True if 'cuda' in self.device else False
        )
        
        # Update scheduler
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer, 
            max_lr=1e-3 * 2,
            epochs=epochs,
            steps_per_epoch=len(train_loader),
            pct_start=0.1
        )
        
        val_loader = None
        if val_size > 0:
            val_dataset = torch.utils.data.TensorDataset(
                torch.FloatTensor(val_seq),
                torch.FloatTensor(val_tgt)
            )
            val_loader = torch.utils.data.DataLoader(
                val_dataset, batch_size=batch_size, shuffle=False,
                num_workers=2, pin_memory=True if 'cuda' in self.device else False
            )
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        best_combined_loss = float('inf')
        
        print("\n" + "="*60)
        print("WORKING CHIMERA TRAINING FOR TARGET PERFORMANCE")
        print("="*60)
        
        for epoch in range(epochs):
            start_time = time.time()
            
            # Training
            self.model.train()
            train_mse_total = train_mae_total = train_huber_total = 0
            num_batches = 0
            
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                predictions = self.model(batch_x, forecast_steps=pred_len)
                
                # Multi-objective loss
                mse_loss = self.mse_criterion(predictions, batch_y)
                mae_loss = self.mae_criterion(predictions, batch_y)
                huber_loss = self.huber_criterion(predictions, batch_y)
                
                # Adaptive weighting to prioritize MSE and MAE equally
                total_loss = 0.45 * mse_loss + 0.45 * mae_loss + 0.1 * huber_loss
                
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)  # Gentler clipping
                self.optimizer.step()
                self.scheduler.step()
                
                train_mse_total += mse_loss.item()
                train_mae_total += mae_loss.item()
                train_huber_total += huber_loss.item()
                num_batches += 1
            
            train_mse = train_mse_total / num_batches
            train_mae = train_mae_total / num_batches
            train_huber = train_huber_total / num_batches
            
            # Validation
            val_mse = val_mae = 0
            if val_loader:
                self.model.eval()
                val_mse_total = val_mae_total = 0
                val_batches = 0
                
                with torch.no_grad():
                    for val_x, val_y in val_loader:
                        val_x, val_y = val_x.to(self.device), val_y.to(self.device)
                        val_pred = self.model(val_x, forecast_steps=pred_len)
                        
                        val_mse_total += self.mse_criterion(val_pred, val_y).item()
                        val_mae_total += self.mae_criterion(val_pred, val_y).item()
                        val_batches += 1
                
                val_mse = val_mse_total / val_batches
                val_mae = val_mae_total / val_batches
                
                # Early stopping based on combined performance
                combined_val_loss = 0.5 * val_mse + 0.5 * val_mae
                if combined_val_loss < best_val_loss:
                    best_val_loss = combined_val_loss
                    patience_counter = 0
                    torch.save(self.model.state_dict(), 'best_working_chimera.pth')
                else:
                    patience_counter += 1
            
            epoch_time = time.time() - start_time
            
            # Progress reporting
            if epoch % 5 == 0:
                if val_loader:
                    msg = f'Epoch {epoch:3d} - Train MSE: {train_mse:.6f}, Train MAE: {train_mae:.6f}, Val MSE: {val_mse:.6f}, Val MAE: {val_mae:.6f}, Time: {epoch_time:.1f}s'
                else:
                    msg = f'Epoch {epoch:3d} - Train MSE: {train_mse:.6f}, Train MAE: {train_mae:.6f}, Time: {epoch_time:.1f}s'
                print(msg)
                self.logger.info(msg)
                
                # Check target achievement
                current_mse = val_mse if val_loader else train_mse
                current_mae = val_mae if val_loader else train_mae
                
                if current_mse < 0.4 and current_mae < 0.4:
                    print(f"🎯 TARGET ACHIEVED at epoch {epoch}! MSE: {current_mse:.6f}, MAE: {current_mae:.6f}")
                    self.logger.info(f"TARGET ACHIEVED at epoch {epoch} - MSE: {current_mse:.6f}, MAE: {current_mae:.6f}")
            
            # Early stopping
            if patience_counter >= early_stopping_patience and val_loader:
                print(f"Early stopping at epoch {epoch}")
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
        
        # Load best model
        if val_loader:
            self.model.load_state_dict(torch.load('best_working_chimera.pth'))
            print("Loaded best model")
        
        final_msg = f"Training completed - Final Train MSE: {train_mse:.6f}, Train MAE: {train_mae:.6f}"
        if val_loader:
            final_msg += f", Best Val Combined: {best_val_loss:.6f}"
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
    print("="*60)
    print("WORKING CHIMERA FOR TARGET PERFORMANCE (MSE < 0.4, MAE < 0.4)")
    print("="*60)
    
    try:
        # Load data
        print("Loading ERSST data...")
        data = np.load('../ersst_monthly_downscaled_50d.npy')
        print(f"Loaded data shape: {data.shape}")
        
        # Enhanced preprocessing for climate data
        print("Climate-specific preprocessing...")
        
        # Remove extreme outliers
        q99 = np.percentile(data, 99, axis=0)
        q1 = np.percentile(data, 1, axis=0)
        data_clipped = np.clip(data, q1, q99)
        
        # Robust standardization
        data_median = np.median(data_clipped, axis=0)
        data_mad = np.median(np.abs(data_clipped - data_median), axis=0)
        data_norm = (data_clipped - data_median) / (data_mad + 1e-6)
        
        # Additional smoothing for stability
        from scipy import ndimage
        for i in range(data_norm.shape[1]):
            data_norm[:, i] = ndimage.gaussian_filter1d(data_norm[:, i], sigma=0.5)
        
        print(f"Processed data range: {data_norm.min():.3f} to {data_norm.max():.3f}")
        
        # Train/test split
        test_size = int(0.15 * len(data_norm))  # Use more test data
        train_data = data_norm[:-test_size]
        test_data = data_norm[-test_size:]
        
        print(f"Train data: {train_data.shape}")
        print(f"Test data: {test_data.shape}")
        
        # Create forecaster with optimal settings
        log_file = f'working_chimera_ersst_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
        forecaster = WorkingChimeraForecaster(
            input_dim=data.shape[1],  # 50 dimensions
            d_model=192,    # Increased capacity
            d_state=96,     # Increased state
            num_layers=6,   # More layers
            lr=3e-4,        # Optimized learning rate
            dropout=0.05,   # Lower dropout
            log_file=log_file
        )
        
        # Train with optimal hyperparameters
        success = forecaster.fit(
            train_data,
            epochs=150,     # Sufficient epochs
            batch_size=12,  # Optimal batch size
            seq_len=144,    # Longer context (12 years)
            pred_len=36,    # 3-year prediction
            validation_split=0.15,
            early_stopping_patience=30,
            debug_first=True
        )
        
        if not success:
            print("❌ Training failed")
            return
        
        print("\n" + "="*60)
        print("FINAL EVALUATION FOR TARGET ACHIEVEMENT")
        print("="*60)
        
        # Comprehensive evaluation
        horizons = [12, 24, 36, 48]  # 1, 2, 3, 4 years
        
        for horizon in horizons:
            if horizon <= len(test_data):
                print(f"\nEvaluating {horizon}-month forecast...")
                
                # Use substantial context
                input_seq = train_data[-200:]
                forecasts = forecaster.predict(input_seq, horizon)
                actual = test_data[:horizon]
                
                # Comprehensive metrics
                mse = np.mean((forecasts - actual) ** 2)
                mae = np.mean(np.abs(forecasts - actual))
                
                # Target achievement check
                target_met = "✅ TARGET MET" if (mse < 0.4 and mae < 0.4) else "❌ Target not met"
                
                print(f"  {horizon:2d}-month: MSE={mse:.6f}, MAE={mae:.6f} {target_met}")
                
                # Per-dimension analysis
                if horizon == 24:  # Focus on 2-year forecast
                    mse_per_dim = np.mean((forecasts - actual) ** 2, axis=0)
                    mae_per_dim = np.mean(np.abs(forecasts - actual), axis=0)
                    
                    best_dims = np.argsort(mse_per_dim)[:5]
                    worst_dims = np.argsort(mse_per_dim)[-5:]
                    
                    print(f"    Best dims (MSE): {[f'D{d+1}' for d in best_dims]} - MSE range: {mse_per_dim[best_dims].min():.6f}-{mse_per_dim[best_dims].max():.6f}")
                    print(f"    Worst dims (MSE): {[f'D{d+1}' for d in worst_dims]} - MSE range: {mse_per_dim[worst_dims].min():.6f}-{mse_per_dim[worst_dims].max():.6f}")
                
                # Log detailed results
                with open(log_file, 'a') as f:
                    f.write(f"\n{horizon}-month forecast evaluation:\n")
                    f.write(f"  MSE: {mse:.6f}\n")
                    f.write(f"  MAE: {mae:.6f}\n")
                    f.write(f"  Target achievement: {'YES' if (mse < 0.4 and mae < 0.4) else 'NO'}\n")
        
        print(f"\nDetailed results logged to: {log_file}")
        print("Model saved as: best_working_chimera.pth")
        print("Evaluation completed!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()