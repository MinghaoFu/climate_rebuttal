import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import numpy as np
import statistics
from typing import Optional, Tuple
import argparse

# ============================================================================
# Layer implementations (simplified versions for standalone testing)
# ============================================================================

class FullAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
        
    def forward(self, queries, keys, values, attn_mask):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1./np.sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        
        if self.mask_flag and attn_mask is not None:
            scores.masked_fill_(attn_mask, -np.inf)
            
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)
        
        if self.output_attention:
            return (V.contiguous(), A)
        else:
            return (V.contiguous(), None)

class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None,
                 d_values=None):
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask
        )
        if isinstance(out, tuple):
            out = out[0]
        
        return self.out_projection(out)

class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        # x = [B, L, D]
        # x = x + self.dropout(self.attention(
        #     x, x, x,
        #     attn_mask = attn_mask
        # ))
        new_x, attn = self.attention(
            x, x, x,
            attn_mask = attn_mask
        )
        x = x + self.dropout(new_x)
        
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1,1))))
        y = self.dropout(self.conv2(y).transpose(-1,1))

        return self.norm2(x+y), attn

class Encoder(nn.Module):
    def __init__(self, attn_layers, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm_layer = norm_layer

    def forward(self, x, attn_mask=None):
        # x = [B, L, D]
        attns = []
        for attn_layer in self.attn_layers:
            x, attn = attn_layer(x, attn_mask=attn_mask)
            attns.append(attn)

        if self.norm_layer is not None:
            x = self.norm_layer(x)

        return x, attns

class DataEmbedding_inverted(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_inverted, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        # x: [Batch, Time, Variate]
        x = self.value_embedding(x)  # [Batch, Time, d_model]
        return self.dropout(x)

# ============================================================================
# iTransformer Model
# ============================================================================

class iTransformer(nn.Module):
    """
    iTransformer model for time series forecasting
    Paper link: https://arxiv.org/abs/2310.06625
    """

    def __init__(self, seq_len, pred_len, enc_in, d_model=128, dropout=0.1, 
                 factor=1, n_heads=8, d_ff=128, e_layers=2, activation='gelu'):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.task_name = "long_term_forecast"
        self.output_attention = False
        
        # Embedding
        self.enc_embedding = DataEmbedding_inverted(enc_in, d_model, embed_type="timeF", freq="h", dropout=dropout)
        
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, factor, attention_dropout=dropout,
                                      output_attention=self.output_attention), d_model, n_heads),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation
                ) for l in range(e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        
        # Decoder
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.projection = nn.Linear(d_model, pred_len, bias=True)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, _, N = x_enc.shape

        # Embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]  # [B, L, D]

# ============================================================================
# Latency Testing Functions
# ============================================================================

def warmup_model(model, device, batch_size=1, seq_len=96, enc_in=82):
    """Warm up the model to avoid first-run overhead"""
    print("Warming up model...")
    model.eval()
    with torch.no_grad():
        for _ in range(10):
            x_enc = torch.randn(batch_size, seq_len, enc_in).to(device)
            x_mark_enc = torch.randn(batch_size, seq_len, 4).to(device)  # 4 time features
            x_dec = torch.randn(batch_size, 6, enc_in).to(device)  # pred_len=6
            x_mark_dec = torch.randn(batch_size, 6, 4).to(device)
            
            _ = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    print("Warmup completed!")

def measure_latency(model, device, batch_size=1, seq_len=96, enc_in=82, num_runs=100):
    """Measure inference latency"""
    model.eval()
    latencies = []
    
    print(f"Measuring latency for {num_runs} runs...")
    print(f"Input shape: [{batch_size}, {seq_len}, {enc_in}]")
    print(f"Predicted length: 6")
    
    with torch.no_grad():
        for i in range(num_runs):
            # Generate random input data
            x_enc = torch.randn(batch_size, seq_len, enc_in).to(device)
            x_mark_enc = torch.randn(batch_size, seq_len, 4).to(device)  # 4 time features
            x_dec = torch.randn(batch_size, 6, enc_in).to(device)  # pred_len=6
            x_mark_dec = torch.randn(batch_size, 6, 4).to(device)
            
            # Synchronize before timing
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            # Measure inference time
            start_time = time.time()
            output = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
            
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            end_time = time.time()
            latency = (end_time - start_time) * 1000  # Convert to milliseconds
            latencies.append(latency)
            
            if (i + 1) % 20 == 0:
                print(f"Completed {i + 1}/{num_runs} runs...")
    
    return latencies

def print_statistics(latencies, model_name, device_name):
    """Print detailed latency statistics"""
    print(f"\n{'='*60}")
    print(f"LATENCY TEST RESULTS - {model_name}")
    print(f"Device: {device_name}")
    print(f"{'='*60}")
    
    mean_latency = statistics.mean(latencies)
    median_latency = statistics.median(latencies)
    std_latency = statistics.stdev(latencies)
    min_latency = min(latencies)
    max_latency = max(latencies)
    
    print(f"Number of runs: {len(latencies)}")
    print(f"Mean latency: {mean_latency:.4f} ms")
    print(f"Median latency: {median_latency:.4f} ms")
    print(f"Standard deviation: {std_latency:.4f} ms")
    print(f"Min latency: {min_latency:.4f} ms")
    print(f"Max latency: {max_latency:.4f} ms")
    print(f"95th percentile: {np.percentile(latencies, 95):.4f} ms")
    print(f"99th percentile: {np.percentile(latencies, 99):.4f} ms")
    
    # Throughput calculation
    throughput = 1000 / mean_latency  # inferences per second
    print(f"Throughput: {throughput:.2f} inferences/second")
    
    print(f"{'='*60}")

def test_different_batch_sizes(model, device, seq_len=96, enc_in=82):
    """Test latency with different batch sizes"""
    batch_sizes = [1, 2, 4, 8, 16]
    results = {}
    
    print(f"\n{'='*60}")
    print("BATCH SIZE COMPARISON")
    print(f"{'='*60}")
    
    for batch_size in batch_sizes:
        print(f"\nTesting batch size: {batch_size}")
        
        # Warmup
        warmup_model(model, device, batch_size, seq_len, enc_in)
        
        # Measure latency
        latencies = measure_latency(model, device, batch_size, seq_len, enc_in, num_runs=50)
        
        mean_latency = statistics.mean(latencies)
        throughput = batch_size * 1000 / mean_latency  # samples per second
        
        results[batch_size] = {
            'mean_latency': mean_latency,
            'throughput': throughput
        }
        
        print(f"Batch size {batch_size}: {mean_latency:.4f} ms, {throughput:.2f} samples/sec")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='iTransformer Latency Test')
    parser.add_argument('--device', type=str, default='auto', 
                       choices=['cpu', 'cuda', 'auto'], 
                       help='Device to run inference on')
    parser.add_argument('--seq_len', type=int, default=96, 
                       help='Input sequence length')
    parser.add_argument('--pred_len', type=int, default=6, 
                       help='Prediction length')
    parser.add_argument('--enc_in', type=int, default=82, 
                       help='Input dimension')
    parser.add_argument('--d_model', type=int, default=128, 
                       help='Model dimension')
    parser.add_argument('--e_layers', type=int, default=2, 
                       help='Number of encoder layers')
    parser.add_argument('--n_heads', type=int, default=8, 
                       help='Number of attention heads')
    parser.add_argument('--batch_size', type=int, default=1, 
                       help='Batch size for testing')
    parser.add_argument('--num_runs', type=int, default=100, 
                       help='Number of runs for latency measurement')
    parser.add_argument('--test_batch_sizes', action='store_true', 
                       help='Test different batch sizes')
    
    args = parser.parse_args()
    
    # Device setup
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"CUDA version: {torch.version.cuda}")
    
    # Model setup
    print(f"\nInitializing iTransformer model...")
    print(f"Parameters: seq_len={args.seq_len}, pred_len={args.pred_len}, enc_in={args.enc_in}")
    print(f"Model config: d_model={args.d_model}, e_layers={args.e_layers}, n_heads={args.n_heads}")
    
    model = iTransformer(
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        enc_in=args.enc_in,
        d_model=args.d_model,
        e_layers=args.e_layers,
        n_heads=args.n_heads
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Warmup
    warmup_model(model, device, args.batch_size, args.seq_len, args.enc_in)
    
    # Measure latency
    latencies = measure_latency(model, device, args.batch_size, args.seq_len, args.enc_in, args.num_runs)
    
    # Print results
    print_statistics(latencies, "iTransformer", str(device))
    
    # Test different batch sizes if requested
    if args.test_batch_sizes:
        batch_results = test_different_batch_sizes(model, device, args.seq_len, args.enc_in)
        
        print(f"\n{'='*60}")
        print("BATCH SIZE SUMMARY")
        print(f"{'='*60}")
        print(f"{'Batch Size':<12} {'Latency (ms)':<15} {'Throughput (samples/sec)':<25}")
        print(f"{'-'*60}")
        for batch_size, result in batch_results.items():
            print(f"{batch_size:<12} {result['mean_latency']:<15.4f} {result['throughput']:<25.2f}")

if __name__ == "__main__":
    main() 