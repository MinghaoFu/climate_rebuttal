import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import numpy as np
import statistics
import argparse

class SimpleiTransformer(nn.Module):
    """
    Simplified iTransformer for latency testing
    """
    def __init__(self, seq_len, pred_len, enc_in, d_model=128, dropout=0.1, 
                 n_heads=8, e_layers=2, activation='gelu'):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.d_model = d_model
        
        # Value embedding: projects features to d_model
        self.value_embedding = nn.Linear(enc_in, d_model)
        
        # Positional embedding
        self.position_embedding = nn.Parameter(torch.randn(1, seq_len, d_model))
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation=activation,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=e_layers)
        
        # Output projection
        self.projection = nn.Linear(d_model, pred_len)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # x_enc: [batch_size, seq_len, enc_in]
        batch_size, seq_len, enc_in = x_enc.shape
        
        # Normalization
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev
        
        # Embedding
        x = self.value_embedding(x_enc)  # [batch_size, seq_len, d_model]
        x = x + self.position_embedding[:, :seq_len, :]
        x = self.dropout(x)
        
        # Transformer encoding
        x = self.encoder(x)  # [batch_size, seq_len, d_model]
        
        # Project to prediction length
        x = self.projection(x)  # [batch_size, seq_len, pred_len]
        x = x.permute(0, 2, 1)  # [batch_size, pred_len, seq_len]
        
        # Take the last enc_in features
        x = x[:, :, :enc_in]  # [batch_size, pred_len, enc_in]
        
        # De-normalization
        x = x * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        x = x + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        
        return x

def warmup_model(model, device, batch_size=1, seq_len=96, enc_in=82):
    """Warm up the model to avoid first-run overhead"""
    print("Warming up model...")
    model.eval()
    with torch.no_grad():
        for _ in range(10):
            x_enc = torch.randn(batch_size, seq_len, enc_in).to(device)
            x_mark_enc = torch.randn(batch_size, seq_len, 4).to(device)
            x_dec = torch.randn(batch_size, 6, enc_in).to(device)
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
            x_mark_enc = torch.randn(batch_size, seq_len, 4).to(device)
            x_dec = torch.randn(batch_size, 6, enc_in).to(device)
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
    
    model = SimpleiTransformer(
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