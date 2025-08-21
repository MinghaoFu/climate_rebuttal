# Causal Discovery Algorithms Latency Test Results

## Test Configuration
- **Input dimension**: 82 variables
- **Number of samples**: 500
- **Number of runs**: 20 per algorithm
- **Device**: CPU (causal-learn algorithms are CPU-based)
- **Data**: Random data with correlations

## Algorithm Performance Summary

### PC Algorithm
- **Mean latency**: 2,230.72 ms (~2.23 seconds)
- **Median latency**: 2,221.61 ms
- **Standard deviation**: 27.94 ms
- **Min latency**: 2,205.58 ms
- **Max latency**: 2,310.82 ms
- **Throughput**: 0.45 inferences/second
- **95th percentile**: 2,304.61 ms
- **99th percentile**: 2,309.58 ms

### FCI Algorithm
- **Mean latency**: 999.09 ms (~1 second)
- **Median latency**: 994.87 ms
- **Standard deviation**: 16.27 ms
- **Min latency**: 986.26 ms
- **Max latency**: 1,049.27 ms
- **Throughput**: 1.00 inferences/second
- **95th percentile**: 1,041.72 ms
- **99th percentile**: 1,047.76 ms

### PC_Stable Algorithm
- **Mean latency**: 2,226.39 ms (~2.23 seconds)
- **Median latency**: 2,224.02 ms
- **Standard deviation**: 20.41 ms
- **Min latency**: 2,192.65 ms
- **Max latency**: 2,285.93 ms
- **Throughput**: 0.45 inferences/second
- **95th percentile**: 2,266.67 ms
- **99th percentile**: 2,282.07 ms

### FCI_Stable Algorithm
- **Mean latency**: 995.52 ms (~1 second)
- **Median latency**: 990.29 ms
- **Standard deviation**: 15.82 ms
- **Min latency**: 984.84 ms
- **Max latency**: 1,042.28 ms
- **Throughput**: 1.00 inferences/second
- **95th percentile**: 1,040.04 ms
- **99th percentile**: 1,041.83 ms

## Performance Comparison

| Algorithm | Mean Latency (ms) | Throughput (inferences/sec) | Relative Speed |
|-----------|-------------------|------------------------------|----------------|
| FCI_Stable | 995.52 | 1.00 | 1.00x (baseline) |
| FCI | 999.09 | 1.00 | 1.00x |
| PC_Stable | 2,226.39 | 0.45 | 2.24x slower |
| PC | 2,230.72 | 0.45 | 2.24x slower |

## Key Observations

1. **FCI vs PC**: FCI algorithms are approximately **2.24x faster** than PC algorithms for this dataset.

2. **Stable vs Non-Stable**: The stable versions show very similar performance to their non-stable counterparts:
   - PC_Stable: 2,226.39 ms vs PC: 2,230.72 ms (0.2% difference)
   - FCI_Stable: 995.52 ms vs FCI: 999.09 ms (0.4% difference)

3. **Consistency**: All algorithms show very consistent performance with low standard deviations:
   - PC: 27.94 ms std dev
   - FCI: 16.27 ms std dev
   - PC_Stable: 20.41 ms std dev
   - FCI_Stable: 15.82 ms std dev

4. **Throughput**: 
   - FCI algorithms: ~1 inference per second
   - PC algorithms: ~0.45 inferences per second

5. **Scalability**: The algorithms show good scalability with the number of variables (82), though the computational complexity grows with the number of variables.

## Algorithm Characteristics

### PC (Peter-Clark) Algorithm
- **Purpose**: Constraint-based causal discovery
- **Assumptions**: Causal Markov condition, faithfulness, no hidden variables
- **Output**: Partially directed acyclic graph (PDAG)
- **Performance**: Slower but more comprehensive

### FCI (Fast Causal Inference) Algorithm
- **Purpose**: Constraint-based causal discovery with hidden variables
- **Assumptions**: Causal Markov condition, faithfulness (allows hidden variables)
- **Output**: Partial ancestral graph (PAG)
- **Performance**: Faster, handles hidden variables

### Stable Versions
- **Purpose**: More robust to order-dependent results
- **Performance**: Minimal overhead compared to non-stable versions
- **Recommendation**: Use stable versions for more reliable results

## Usage Recommendations

1. **For real-time applications**: Use FCI algorithms (1 inference/second)
2. **For accuracy over speed**: Use PC algorithms (more comprehensive)
3. **For reliability**: Use stable versions (minimal performance cost)
4. **For large datasets**: Consider sampling or dimensionality reduction

## Test Script Usage

```bash
# Basic test
python causal_algorithms_latency_test_final.py --n_variables 82 --n_samples 500 --num_runs 20

# Test different sample sizes
python causal_algorithms_latency_test_final.py --test_sample_sizes

# Custom parameters
python causal_algorithms_latency_test_final.py \
    --n_variables 82 \
    --n_samples 500 \
    --num_runs 50 \
    --seed 42
```

## Notes

- All algorithms use Fisher's Z test for independence testing
- Alpha level set to 0.05 for all tests
- Results are based on random data with correlations
- Performance may vary with different data characteristics
- CDNOD algorithm was excluded due to compatibility issues with the current setup 