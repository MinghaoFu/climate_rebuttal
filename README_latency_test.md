# iTransformer Latency Test

This script tests the inference latency of the iTransformer model with your specified parameters:
- Input dimension: 82
- Predicted length: 6

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements_latency_test.txt
```

### 2. Basic Latency Test
```bash
python itransformer_latency_test.py
```

### 3. Test with Different Batch Sizes
```bash
python itransformer_latency_test.py --test_batch_sizes
```

### 4. Custom Parameters
```bash
python itransformer_latency_test.py \
    --seq_len 96 \
    --pred_len 6 \
    --enc_in 82 \
    --d_model 128 \
    --e_layers 2 \
    --n_heads 8 \
    --batch_size 1 \
    --num_runs 100
```

## Command Line Arguments

- `--device`: Device to run inference on (`cpu`, `cuda`, or `auto`)
- `--seq_len`: Input sequence length (default: 96)
- `--pred_len`: Prediction length (default: 6)
- `--enc_in`: Input dimension (default: 82)
- `--d_model`: Model dimension (default: 128)
- `--e_layers`: Number of encoder layers (default: 2)
- `--n_heads`: Number of attention heads (default: 8)
- `--batch_size`: Batch size for testing (default: 1)
- `--num_runs`: Number of runs for latency measurement (default: 100)
- `--test_batch_sizes`: Test different batch sizes (1, 2, 4, 8, 16)

## Output

The script will provide detailed latency statistics including:
- Mean, median, min, max latency
- Standard deviation
- 95th and 99th percentiles
- Throughput (inferences per second)
- Parameter count

## Example Output

```
============================================================
LATENCY TEST RESULTS - iTransformer
Device: cuda:0
============================================================
Number of runs: 100
Mean latency: 12.3456 ms
Median latency: 12.1234 ms
Standard deviation: 0.5678 ms
Min latency: 11.2345 ms
Max latency: 14.5678 ms
95th percentile: 13.4567 ms
99th percentile: 14.1234 ms
Throughput: 81.02 inferences/second
============================================================
```

## Notes

- The script includes a warmup phase to avoid first-run overhead
- For GPU testing, CUDA synchronization is used for accurate timing
- The model uses the inverted embedding approach as described in the iTransformer paper
- All dependencies are included in the script (no external imports needed) 