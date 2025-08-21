import numpy as np
import time
import statistics
from causallearn.search.ConstraintBased.CDNOD import cdnod

def generate_cdnod_data(n_samples, n_variables, seed=None):
    """Generate data suitable for CDNOD"""
    if seed is not None:
        np.random.seed(seed)
    
    # Generate data with time-varying patterns
    data = np.random.randn(n_samples, n_variables)
    
    # Add time-varying correlations
    time_factor = np.linspace(0, 1, n_samples).reshape(-1, 1)
    
    # Make some variables time-dependent
    for i in range(n_variables // 3):
        if i + 1 < n_variables:
            data[:, i+1] += 0.3 * data[:, i] * time_factor.flatten() + 0.1 * np.random.randn(n_samples)
    
    return data

def test_cdnod():
    """Test CDNOD algorithm"""
    print("Testing CDNOD algorithm...")
    
    # Generate test data
    n_samples, n_variables = 200, 82
    data = generate_cdnod_data(n_samples, n_variables, seed=42)
    print(f"Data shape: {data.shape}")
    
    # Create context index (time index)
    c_indx = np.arange(n_samples)  # Use sample index as time
    
    # Warmup
    print("Warming up CDNOD...")
    try:
        for _ in range(3):
            _ = cdnod(data, c_indx, alpha=0.05, indep_test='fisherz')
        print("CDNOD warmup completed!")
    except Exception as e:
        print(f"CDNOD warmup failed: {e}")
        return None
    
    # Measure latency
    print("Measuring CDNOD latency...")
    latencies = []
    num_runs = 10
    
    for i in range(num_runs):
        try:
            start_time = time.time()
            result = cdnod(data, c_indx, alpha=0.05, indep_test='fisherz')
            end_time = time.time()
            latency = (end_time - start_time) * 1000
            latencies.append(latency)
            print(f"Run {i+1}: {latency:.4f} ms")
        except Exception as e:
            print(f"Error in run {i+1}: {e}")
            continue
    
    if latencies:
        mean_latency = statistics.mean(latencies)
        std_latency = statistics.stdev(latencies) if len(latencies) > 1 else 0
        print(f"\nCDNOD Results:")
        print(f"Mean latency: {mean_latency:.4f} ms")
        print(f"Standard deviation: {std_latency:.4f} ms")
        print(f"Format: {mean_latency:.4f}±{std_latency:.4f}")
        return mean_latency, std_latency
    else:
        print("No successful CDNOD runs")
        return None

if __name__ == "__main__":
    test_cdnod() 