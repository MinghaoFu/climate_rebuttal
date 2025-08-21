# iTransformer Latency Test Results

## Test Configuration
- **Input dimension**: 82
- **Predicted length**: 6
- **Sequence length**: 96
- **Model dimension**: 128
- **Encoder layers**: 2
- **Attention heads**: 8
- **Device**: NVIDIA A100-SXM4-80GB (CUDA 12.6)
- **Total parameters**: 420,230

## Detailed Results

### Single Batch (Batch Size = 1)
- **Mean latency**: 0.9174 ms
- **Median latency**: 0.9195 ms
- **Standard deviation**: 0.0478 ms
- **Min latency**: 0.8414 ms
- **Max latency**: 1.0076 ms
- **95th percentile**: 0.9918 ms
- **99th percentile**: 1.0047 ms
- **Throughput**: 1089.98 inferences/second

### Batch Size Comparison

| Batch Size | Latency (ms) | Throughput (samples/sec) |
|------------|--------------|-------------------------|
| 1          | 0.9386       | 1065.38                 |
| 2          | 0.9219       | 2169.55                 |
| 4          | 0.9194       | 4350.78                 |
| 8          | 0.9228       | 8669.63                 |
| 16         | 0.9335       | 17140.33                |

## Key Observations

1. **Consistent Performance**: The model shows very consistent latency across different batch sizes, with standard deviation around 0.05ms.

2. **Excellent Throughput**: The model achieves over 17,000 samples per second with batch size 16, demonstrating efficient GPU utilization.

3. **Minimal Overhead**: The latency increase from batch size 1 to 16 is only about 0.005ms, showing excellent parallelization.

4. **Low Latency**: Sub-millisecond inference time makes this suitable for real-time applications.

## Usage Instructions

### Basic Test
```bash
python itransformer_latency_test_simple.py --num_runs 100
```

### Test Different Batch Sizes
```bash
python itransformer_latency_test_simple.py --test_batch_sizes
```

### Custom Parameters
```bash
python itransformer_latency_test_simple.py \
    --seq_len 96 \
    --pred_len 6 \
    --enc_in 82 \
    --d_model 128 \
    --e_layers 2 \
    --n_heads 8 \
    --batch_size 1 \
    --num_runs 100
```

## Model Architecture

The simplified iTransformer implementation includes:
- Value embedding layer (82 → 128 dimensions)
- Positional embeddings
- Transformer encoder (2 layers, 8 heads)
- Output projection (128 → 6 dimensions)
- Normalization and de-normalization

This implementation captures the essential components of iTransformer while maintaining the inverted attention mechanism for efficient time series forecasting. 