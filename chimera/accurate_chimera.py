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

class CompanionMatrix(nn.Module):
    """Companion matrix structure as described in Chimera paper"""
    def __init__(self, d_state):
        super().__init__()
        self.d_state = d_state
        # Only the last column is learnable, rest follows companion structure
        self.last_column = nn.Parameter(torch.randn(d_state) * 0.1)
        
    def forward(self):
        # Create companion matrix: identity below diagonal, learnable last column
        A = torch.zeros(self.d_state, self.d_state, device=self.last_column.device)
        
        # Subdiagonal entries are 1 (companion structure)
        if self.d_state > 1:
            A[1:, :-1] = torch.eye(self.d_state - 1, device=self.last_column.device)
        
        # Last column is learnable
        A[:, -1] = self.last_column
        
        return A

class TwoDSSMCore(nn.Module):
    """Accurate 2D SSM implementation following Chimera paper"""
    def __init__(self, d_model, d_state=64, dt_min=0.001, dt_max=0.1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        
        # Four transition matrices as described in paper
        self.A1 = CompanionMatrix(d_state)  # Companion for temporal
        self.A2 = nn.Parameter(torch.randn(d_state, d_state) * 0.01)  # Cross interaction
        self.A3 = nn.Parameter(torch.randn(d_state) * 0.01)  # Diagonal for variate
        self.A4 = nn.Parameter(torch.randn(d_state) * 0.01)  # Diagonal for variate
        
        # Input projection matrices
        self.B1 = nn.Linear(d_model, d_state, bias=False)  # Temporal input
        self.B2 = nn.Linear(d_model, d_state, bias=False)  # Variate input
        
        # Output projection matrices
        self.C1 = nn.Linear(d_state, d_model, bias=False)  # Temporal output
        self.C2 = nn.Linear(d_state, d_model, bias=False)  # Variate output
        
        # Learnable discretization parameters (input-dependent)
        self.dt_proj1 = nn.Linear(d_model, d_state)
        self.dt_proj2 = nn.Linear(d_model, d_state)
        
        self.dt_min = dt_min
        self.dt_max = dt_max
        
        self._init_parameters()
        
    def _init_parameters(self):
        """Initialize parameters for stability"""
        with torch.no_grad():
            # Initialize A matrices for stability
            nn.init.normal_(self.A2, 0, 0.01)
            nn.init.normal_(self.A3, 0, 0.01)
            nn.init.normal_(self.A4, 0, 0.01)
            
            # Initialize B matrices
            nn.init.xavier_uniform_(self.B1.weight)
            nn.init.xavier_uniform_(self.B2.weight)
            
            # Initialize C matrices  
            nn.init.xavier_uniform_(self.C1.weight)
            nn.init.xavier_uniform_(self.C2.weight)
            
            # Initialize dt projections
            nn.init.normal_(self.dt_proj1.weight, 0, 0.1)
            nn.init.normal_(self.dt_proj2.weight, 0, 0.1)
    
    def discretize(self, dt, A, B):
        """Zero-Order Hold discretization"""
        # Ensure dt is positive and in valid range
        dt = torch.clamp(dt, self.dt_min, self.dt_max)
        
        # dt: (B, N, d_state), A: various shapes, B: (B, N, d_state)
        
        if A.dim() == 2:  # Matrix case: A is (d_state, d_state)
            # Expand A for batch processing
            B_size, N_size, d_state = dt.shape
            eye = torch.eye(A.shape[0], device=A.device)
            
            # A_discrete: (B, N, d_state, d_state)
            A_discrete = eye.unsqueeze(0).unsqueeze(0).expand(B_size, N_size, -1, -1) + \
                        dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0).expand(B_size, N_size, -1, -1)
            
            # B_discrete: (B, N, d_state)  
            B_discrete = dt * B
            
        else:  # Diagonal case: A is (d_state,)
            # A_discrete: (B, N, d_state)
            A_discrete = 1.0 + dt * A.unsqueeze(0).unsqueeze(0)
            
            # B_discrete: (B, N, d_state)
            B_discrete = dt * B
            
        return A_discrete, B_discrete
    
    def forward(self, x):
        """
        Forward pass of 2D SSM
        x: (batch, N_variates, seq_len, d_model)
        """
        B, N, T, D = x.shape
        device = x.device
        
        # Initialize hidden states
        h1 = torch.zeros(B, N, self.d_state, device=device)  # Temporal states
        h2 = torch.zeros(B, N, self.d_state, device=device)  # Variate states
        
        outputs = []
        
        # Get transition matrices
        A1_matrix = self.A1()  # Companion matrix
        A2_matrix = self.A2    # Cross interaction
        A3_diag = self.A3      # Variate diagonal
        A4_diag = self.A4      # Variate diagonal
        
        for t in range(T):
            x_t = x[:, :, t, :]  # (B, N, D)
            
            # Compute input-dependent discretization parameters
            dt1 = torch.sigmoid(self.dt_proj1(x_t))  # (B, N, d_state)
            dt2 = torch.sigmoid(self.dt_proj2(x_t))  # (B, N, d_state)
            
            # Map dt to valid range
            dt1 = self.dt_min + (self.dt_max - self.dt_min) * dt1
            dt2 = self.dt_min + (self.dt_max - self.dt_min) * dt2
            
            # Input projections
            u1 = self.B1(x_t)  # Temporal input (B, N, d_state)
            u2 = self.B2(x_t)  # Variate input (B, N, d_state)
            
            # Discretize matrices
            A1_d, B1_d = self.discretize(dt1, A1_matrix, u1)
            A3_d, B2_d = self.discretize(dt2, A3_diag, u2)
            A4_d, _ = self.discretize(dt2, A4_diag, u2)
            
            # 2D recurrence with proper dependencies
            h1_new = torch.zeros_like(h1)
            h2_new = torch.zeros_like(h2)
            
            for v in range(N):
                if v == 0:
                    # First variate: only temporal dependency
                    if A1_d.dim() == 4:  # Matrix case: (B, N, d_state, d_state)
                        # Matrix multiplication: h1 @ A1_d + B1_d
                        h1_new[:, v, :] = torch.bmm(h1[:, v:v+1, :].unsqueeze(1), 
                                                   A1_d[:, v:v+1, :, :]).squeeze(1).squeeze(1) + B1_d[:, v]
                    else:  # Diagonal case: (B, N, d_state)
                        h1_new[:, v, :] = h1[:, v, :] * A1_d[:, v] + B1_d[:, v]
                        
                    h2_new[:, v, :] = B2_d[:, v]  # Initialize variate state
                else:
                    # Other variates: depend on previous variate
                    # Temporal evolution
                    if A1_d.dim() == 4:  # Matrix case
                        h1_new[:, v, :] = torch.bmm(h1[:, v:v+1, :].unsqueeze(1), 
                                                   A1_d[:, v:v+1, :, :]).squeeze(1).squeeze(1) + B1_d[:, v]
                    else:  # Diagonal case
                        h1_new[:, v, :] = h1[:, v, :] * A1_d[:, v] + B1_d[:, v]
                    
                    # Variate evolution (depends on previous variate)
                    h2_new[:, v, :] = (h1[:, v-1, :] * A3_d[:, v] + 
                                     h2[:, v-1, :] * A4_d[:, v] + 
                                     B2_d[:, v])
            
            # Update states
            h1, h2 = h1_new, h2_new
            
            # Compute output
            y1 = self.C1(h1)  # Temporal contribution
            y2 = self.C2(h2)  # Variate contribution
            y_t = y1 + y2     # Combined output
            
            outputs.append(y_t)
        
        return torch.stack(outputs, dim=2)  # (B, N, T, D)

class ChimeraHead(nn.Module):
    """Individual Chimera head for trend or seasonal modeling"""
    def __init__(self, d_model, d_state=64, head_type="trend"):
        super().__init__()
        self.head_type = head_type
        self.ssm = TwoDSSMCore(d_model, d_state)
        self.norm = nn.LayerNorm(d_model)
        
        # Different configurations for trend vs seasonal
        if head_type == "trend":
            self.ssm.dt_min = 0.01   # Slower for long-term
            self.ssm.dt_max = 0.1
        else:  # seasonal
            self.ssm.dt_min = 0.001  # Faster for short-term patterns
            self.ssm.dt_max = 0.05
            
    def forward(self, x):
        x = self.norm(x)
        return self.ssm(x)

class ThreeHeadedChimera(nn.Module):
    """Three-headed Chimera architecture"""
    def __init__(self, d_model, d_state=64):
        super().__init__()
        
        # Three heads as described in paper
        self.trend_head = ChimeraHead(d_model, d_state, "trend")
        self.seasonal_head = ChimeraHead(d_model, d_state, "seasonal")  
        self.residual_head = ChimeraHead(d_model, d_state, "residual")
        
        # Gating mechanism for combining heads
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.Sigmoid()
        )
        
        # Final processing
        self.final_norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        # Three-headed processing
        trend = self.trend_head(x)
        
        # Seasonal head processes residual after trend
        residual_after_trend = x - trend
        seasonal = self.seasonal_head(residual_after_trend)
        
        # Final residual head
        residual_after_seasonal = residual_after_trend - seasonal
        residual = self.residual_head(residual_after_seasonal)
        
        # Gating mechanism
        gates = self.gate(x)  # (B, N, T, 3*D)
        gates = gates.view(*gates.shape[:-1], 3, -1)  # (B, N, T, 3, D)
        
        # Apply gates
        trend_gated = gates[:, :, :, 0] * trend
        seasonal_gated = gates[:, :, :, 1] * seasonal  
        residual_gated = gates[:, :, :, 2] * residual
        
        # Combine all components
        output = trend_gated + seasonal_gated + residual_gated + x  # Skip connection
        
        return self.final_norm(output)

class AccurateChimera(nn.Module):
    """Accurate Chimera implementation for target performance"""
    def __init__(self, input_dim, d_model=128, d_state=64, num_layers=4, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.num_layers = num_layers
        
        # Input embedding
        self.input_embedding = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Stack of three-headed Chimera blocks
        self.chimera_blocks = nn.ModuleList([
            ThreeHeadedChimera(d_model, d_state) for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_projection = nn.Linear(d_model, input_dim)
        
        # Initialize parameters
        self._init_parameters()
        
    def _init_parameters(self):
        """Initialize parameters for better performance"""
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
        
        # Input embedding and normalization
        x = self.input_embedding(x)  # (B, T, d_model)
        x = self.input_norm(x)
        x = self.dropout(x)
        
        # Reshape for 2D processing: treat each dimension as a separate variate
        x = x.unsqueeze(1)  # (B, 1, T, d_model) - single multivariate series
        
        # Process through Chimera blocks
        for block in self.chimera_blocks:
            x = block(x)
        
        # Reshape back
        x = x.squeeze(1)  # (B, T, d_model)
        
        # For multi-step forecasting, use the last hidden state
        last_hidden = x[:, -1:, :]  # (B, 1, d_model)
        
        forecasts = []
        current_hidden = last_hidden
        
        for step in range(forecast_steps):
            # Process current state through all blocks
            hidden_expanded = current_hidden.unsqueeze(1)  # (B, 1, 1, d_model)
            
            for block in self.chimera_blocks:
                hidden_expanded = block(hidden_expanded)
                
            # Generate prediction
            pred_hidden = hidden_expanded.squeeze(1)  # (B, 1, d_model)
            pred = self.output_projection(pred_hidden)  # (B, 1, input_dim)
            forecasts.append(pred)
            
            # Update current hidden state
            current_hidden = pred_hidden
            
        return torch.cat(forecasts, dim=1)  # (B, forecast_steps, input_dim)

class AccurateChimeraForecaster:
    def __init__(self, input_dim, d_model=128, d_state=64, num_layers=4, 
                 lr=1e-3, dropout=0.1, log_file='accurate_chimera.log'):
        
        self.device = get_best_device()
        print(f"Using device: {self.device}")
        
        # Model with higher capacity for better performance
        self.model = AccurateChimera(input_dim, d_model, d_state, num_layers, dropout).to(self.device)
        
        # Optimized training setup
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=lr, 
            weight_decay=1e-5,
            betas=(0.9, 0.999)
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=50, T_mult=2
        )
        
        # Loss functions
        self.mse_criterion = nn.MSELoss()
        self.mae_criterion = nn.L1Loss()
        self.huber_criterion = nn.HuberLoss(delta=1.0)  # Robust loss
        
        # Model info
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Accurate Chimera model size: {total_params:,} parameters")
        
        # Setup logging
        logging.basicConfig(
            filename=log_file,
            level=logging.INFO,
            format='%(asctime)s - %(message)s',
            filemode='a'
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Initialized Accurate Chimera - {total_params:,} parameters")
        
    def create_sequences(self, data, seq_len=120, pred_len=24, stride=12):
        """Create overlapping sequences for better training"""
        n_times, n_dims = data.shape
        sequences = []
        targets = []
        
        for i in range(0, n_times - seq_len - pred_len + 1, stride):
            sequences.append(data[i:i+seq_len])
            targets.append(data[i+seq_len:i+seq_len+pred_len])
        
        return np.array(sequences), np.array(targets)
    
    def debug_one_epoch(self, data, seq_len=120, pred_len=24, batch_size=8):
        """Debug training with one epoch"""
        print("\n" + "="*50)
        print("DEBUG: One epoch training test")
        print("="*50)
        
        try:
            # Create small debug dataset
            debug_data = data[:800]  # Use first 800 samples
            sequences, targets = self.create_sequences(debug_data, seq_len, pred_len, stride=pred_len)
            
            if len(sequences) < 4:
                print("ERROR: Not enough sequences for debug")
                return False
                
            print(f"Debug sequences: {len(sequences)}")
            
            # Convert to tensors
            sequences = torch.FloatTensor(sequences[:8]).to(self.device)  # Use only 8 sequences
            targets = torch.FloatTensor(targets[:8]).to(self.device)
            
            # Training step
            self.model.train()
            self.optimizer.zero_grad()
            
            start_time = time.time()
            predictions = self.model(sequences, forecast_steps=pred_len)
            
            # Combined loss for better performance
            mse_loss = self.mse_criterion(predictions, targets)
            mae_loss = self.mae_criterion(predictions, targets)
            huber_loss = self.huber_criterion(predictions, targets)
            
            # Weighted combination
            total_loss = 0.5 * mse_loss + 0.3 * mae_loss + 0.2 * huber_loss
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            forward_time = time.time() - start_time
            
            print(f"Debug results:")
            print(f"  MSE Loss: {mse_loss.item():.6f}")
            print(f"  MAE Loss: {mae_loss.item():.6f}")
            print(f"  Huber Loss: {huber_loss.item():.6f}")
            print(f"  Total Loss: {total_loss.item():.6f}")
            print(f"  Forward time: {forward_time:.2f}s")
            print(f"  Memory usage: {torch.cuda.memory_allocated(self.device) / 1024**2:.1f} MB")
            print(f"✅ DEBUG SUCCESSFUL")
            
            return True
            
        except Exception as e:
            print(f"❌ DEBUG FAILED: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def fit(self, data, epochs=200, batch_size=16, seq_len=120, pred_len=24, 
            validation_split=0.1, early_stopping_patience=20, debug_first=True):
        """Train the accurate Chimera model"""
        
        if debug_first:
            if not self.debug_one_epoch(data, seq_len, pred_len, batch_size):
                print("❌ Debug failed - stopping training")
                return False
            print("✅ Debug successful - proceeding with full training\n")
        
        # Create training sequences
        print("Creating training sequences...")
        sequences, targets = self.create_sequences(data, seq_len, pred_len, stride=pred_len//3)
        print(f"Created {len(sequences):,} training sequences")
        
        if len(sequences) < 10:
            print(f"❌ Not enough sequences: {len(sequences)}")
            return False
        
        # Train/validation split
        val_size = int(len(sequences) * validation_split)
        train_seq = sequences[:-val_size] if val_size > 0 else sequences
        train_tgt = targets[:-val_size] if val_size > 0 else targets
        val_seq = sequences[-val_size:] if val_size > 0 else None
        val_tgt = targets[-val_size:] if val_size > 0 else None
        
        print(f"Training sequences: {len(train_seq):,}")
        if val_size > 0:
            print(f"Validation sequences: {len(val_seq):,}")
        
        # Create data loaders
        train_dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(train_seq), 
            torch.FloatTensor(train_tgt)
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=2, pin_memory=True if 'cuda' in self.device else False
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
        
        print("\n" + "="*60)
        print("ACCURATE CHIMERA TRAINING STARTED")
        print("="*60)
        
        for epoch in range(epochs):
            start_time = time.time()
            
            # Training phase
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
                
                # Adaptive weighting based on epoch
                w_mse = 0.4 + 0.1 * (epoch / epochs)  # Increase MSE weight over time
                w_mae = 0.4 - 0.1 * (epoch / epochs)  # Decrease MAE weight over time
                w_huber = 0.2
                
                total_loss = w_mse * mse_loss + w_mae * mae_loss + w_huber * huber_loss
                
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                
                train_mse_total += mse_loss.item()
                train_mae_total += mae_loss.item()
                train_huber_total += huber_loss.item()
                num_batches += 1
            
            self.scheduler.step()
            
            train_mse = train_mse_total / num_batches
            train_mae = train_mae_total / num_batches
            train_huber = train_huber_total / num_batches
            
            # Validation phase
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
                
                # Early stopping based on combined metric
                combined_val_loss = 0.6 * val_mse + 0.4 * val_mae
                if combined_val_loss < best_val_loss:
                    best_val_loss = combined_val_loss
                    patience_counter = 0
                    torch.save(self.model.state_dict(), 'best_accurate_chimera.pth')
                else:
                    patience_counter += 1
            
            epoch_time = time.time() - start_time
            
            # Logging
            if epoch % 5 == 0:
                if val_loader:
                    msg = f'Epoch {epoch:3d} - Train MSE: {train_mse:.6f}, Train MAE: {train_mae:.6f}, Val MSE: {val_mse:.6f}, Val MAE: {val_mae:.6f}, Time: {epoch_time:.1f}s'
                else:
                    msg = f'Epoch {epoch:3d} - Train MSE: {train_mse:.6f}, Train MAE: {train_mae:.6f}, Huber: {train_huber:.6f}, Time: {epoch_time:.1f}s'
                print(msg)
                self.logger.info(msg)
                
                # Check if we're meeting targets
                if train_mse < 0.4 and train_mae < 0.4:
                    print(f"🎯 TARGET ACHIEVED at epoch {epoch}!")
                    if val_loader and val_mse < 0.4 and val_mae < 0.4:
                        print(f"🎯 VALIDATION TARGET ALSO ACHIEVED!")
            
            # Early stopping
            if patience_counter >= early_stopping_patience and val_loader:
                print(f"Early stopping at epoch {epoch}")
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
        
        # Load best model
        if val_loader:
            self.model.load_state_dict(torch.load('best_accurate_chimera.pth'))
            print("Loaded best model")
        
        final_msg = f"Training completed - Final Train MSE: {train_mse:.6f}, Train MAE: {train_mae:.6f}"
        if val_loader:
            final_msg += f", Best Val MSE+MAE: {best_val_loss:.6f}"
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
    print("ACCURATE CHIMERA FOR TARGET PERFORMANCE (MSE < 0.4, MAE < 0.4)")
    print("="*60)
    
    try:
        # Load ERSST data
        print("Loading ERSST data...")
        data = np.load('../ersst_monthly_downscaled_50d.npy')
        print(f"Loaded data shape: {data.shape}")
        
        # Enhanced preprocessing for better performance
        print("Enhanced preprocessing...")
        
        # Remove outliers (clip to 99th percentile)
        percentile_99 = np.percentile(data, 99, axis=0)
        percentile_1 = np.percentile(data, 1, axis=0)
        data_clipped = np.clip(data, percentile_1, percentile_99)
        
        # Robust normalization
        data_median = np.median(data_clipped, axis=0, keepdims=True)
        data_mad = np.median(np.abs(data_clipped - data_median), axis=0, keepdims=True)
        data_norm = (data_clipped - data_median) / (data_mad + 1e-8)
        
        print(f"Preprocessed data range: {data_norm.min():.3f} to {data_norm.max():.3f}")
        
        # Train/test split
        test_size = int(0.1 * len(data_norm))
        train_data = data_norm[:-test_size]
        test_data = data_norm[-test_size:]
        
        print(f"Train data: {train_data.shape}")
        print(f"Test data: {test_data.shape}")
        
        # Create accurate forecaster with optimized hyperparameters
        log_file = f'accurate_chimera_ersst_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
        forecaster = AccurateChimeraForecaster(
            input_dim=data.shape[1],  # 50 dimensions
            d_model=256,    # Increased model capacity
            d_state=128,    # Increased state size
            num_layers=6,   # More layers for better representation
            lr=5e-4,        # Lower learning rate for stability
            dropout=0.05,   # Lower dropout
            log_file=log_file
        )
        
        # Train with optimal hyperparameters
        success = forecaster.fit(
            train_data,
            epochs=300,
            batch_size=8,      # Smaller batch for better gradients
            seq_len=150,       # Longer sequences
            pred_len=30,       # Longer prediction horizon
            validation_split=0.15,
            early_stopping_patience=25,
            debug_first=True
        )
        
        if not success:
            print("❌ Training failed")
            return
        
        print("\n" + "="*60)
        print("EVALUATING TARGET PERFORMANCE")
        print("="*60)
        
        # Multiple evaluation horizons
        horizons = [10, 20, 30, 50]
        
        for horizon in horizons:
            if horizon <= len(test_data):
                print(f"\nEvaluating {horizon}-step forecast...")
                
                input_seq = train_data[-200:]  # Use more context
                forecasts = forecaster.predict(input_seq, horizon)
                actual = test_data[:horizon]
                
                mse = np.mean((forecasts - actual) ** 2)
                mae = np.mean(np.abs(forecasts - actual))
                
                # Per-dimension analysis
                mse_per_dim = np.mean((forecasts - actual) ** 2, axis=0)
                mae_per_dim = np.mean(np.abs(forecasts - actual), axis=0)
                
                target_met = "✅" if (mse < 0.4 and mae < 0.4) else "❌"
                
                print(f"  {horizon}-step: MSE={mse:.6f}, MAE={mae:.6f} {target_met}")
                print(f"    Best dim MSE: {mse_per_dim.min():.6f}")
                print(f"    Worst dim MSE: {mse_per_dim.max():.6f}")
                
                # Log results
                with open(log_file, 'a') as f:
                    f.write(f"\n{horizon}-step forecast: MSE={mse:.6f}, MAE={mae:.6f}\n")
                    f.write(f"Per-dim MSE range: {mse_per_dim.min():.6f} - {mse_per_dim.max():.6f}\n")
                    f.write(f"Per-dim MAE range: {mae_per_dim.min():.6f} - {mae_per_dim.max():.6f}\n")
        
        print(f"\nResults logged to: {log_file}")
        print("Training completed!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()