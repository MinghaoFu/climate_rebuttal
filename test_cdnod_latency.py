import numpy as np
import time
import statistics
from causallearn.search.ConstraintBased.CDNOD import cdnod

def generate_cdnod_data(n_samples, n_variables, seed=None):
    """Generate data suitable for CDNOD"""
    if seed is not None:
        np.random.seed(seed)
    
    # Generate simple test data
    data = np.random.randn(n_samples, n_variables)
    
    # Add some correlations to make it more realistic
    for i in range(n_variables // 2):
        if i + 1 < n_variables:
            data[:, i+1] += 0.3 * data[:, i] + 0.1 * np.random.randn(n_samples)
    
    return data

def warmup_cdnod(data, c_indx):
    """Warm up CDNOD algorithm"""
    print("Warming up CDNOD...")
    try:
        for _ in range(3):
            _ = cdnod(data, c_indx, alpha=0.05, indep_test='fisherz', verbose=False)
        print("CDNOD warmup completed!")
        return True
    except Exception as e:
        print(f"CDNOD warmup failed: {e}")
        return False

def measure_cdnod_latency(data, c_indx, num_runs=20):
    """Measure CDNOD latency"""
    latencies = []
    
    print(f"Measuring CDNOD latency for {num_runs} runs...")
    print(f"Data shape: {data.shape}")
    
    for i in range(num_runs):
        try:
            start_time = time.time()
            result = cdnod(data, c_indx, alpha=0.05, indep_test='fisherz', verbose=False)
            end_time = time.time()
            latency = (end_time - start_time) * 1000
            latencies.append(latency)
            
            if (i + 1) % 5 == 0:
                print(f"Completed {i + 1}/{num_runs} runs...")
                
        except Exception as e:
            print(f"Error in run {i+1}: {e}")
            continue
    
    return latencies

def print_cdnod_statistics(latencies):
    """Print CDNOD statistics"""
    if not latencies:
        print("No successful CDNOD runs")
        return None, None
    
    mean_latency = statistics.mean(latencies)
    std_latency = statistics.stdev(latencies) if len(latencies) > 1 else 0
    
    print(f"\n{'='*60}")
    print(f"CDNOD LATENCY TEST RESULTS")
    print(f"{'='*60}")
    print(f"Number of successful runs: {len(latencies)}")
    print(f"Mean latency: {mean_latency:.4f} ms")
    print(f"Standard deviation: {std_latency:.4f} ms")
    print(f"Min latency: {min(latencies):.4f} ms")
    print(f"Max latency: {max(latencies):.4f} ms")
    print(f"95th percentile: {np.percentile(latencies, 95):.4f} ms")
    print(f"99th percentile: {np.percentile(latencies, 99):.4f} ms")
    print(f"Throughput: {1000/mean_latency:.2f} inferences/second")
    print(f"Format: {mean_latency:.4f}±{std_latency:.4f}")
    print(f"{'='*60}")
    
    return mean_latency, std_latency

def main():
    # Generate test data
    n_samples, n_variables = 200, 82
    data = generate_cdnod_data(n_samples, n_variables, seed=42)
    c_indx = np.arange(n_samples).reshape(-1, 1)  # Reshaped as required
    
    print(f"CDNOD Latency Test")
    print(f"Number of variables: {n_variables}")
    print(f"Number of samples: {n_samples}")
    print(f"Data shape: {data.shape}")
    print(f"Context index shape: {c_indx.shape}")
    
    # Warmup
    if warmup_cdnod(data, c_indx):
        # Measure latency
        latencies = measure_cdnod_latency(data, c_indx, num_runs=20)
        
        # Print results
        mean_latency, std_latency = print_cdnod_statistics(latencies)
        
        if mean_latency is not None:
            print(f"\nCDNOD Result for table: {mean_latency:.4f}±{std_latency:.4f}")
    else:
        print("CDNOD test failed")

if __name__ == "__main__":
    main() 