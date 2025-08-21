import numpy as np
import time
import statistics
import argparse
from causallearn.search.ConstraintBased.PC import pc
from causallearn.search.ConstraintBased.FCI import fci
from causallearn.search.ConstraintBased.CDNOD import cdnod
from causallearn.utils.cit import fisherz
from causallearn.utils.GraphUtils import GraphUtils
import warnings
warnings.filterwarnings('ignore')

def generate_random_data(n_samples, n_variables, seed=None):
    """Generate random data for testing"""
    if seed is not None:
        np.random.seed(seed)
    
    # Generate random data with some correlations
    data = np.random.randn(n_samples, n_variables)
    
    # Add some correlations to make it more realistic
    for i in range(n_variables // 2):
        if i + 1 < n_variables:
            data[:, i+1] += 0.3 * data[:, i] + 0.1 * np.random.randn(n_samples)
    
    return data

def warmup_algorithm(algorithm_func, data, algorithm_name):
    """Warm up the algorithm to avoid first-run overhead"""
    print(f"Warming up {algorithm_name}...")
    try:
        for _ in range(3):
            _ = algorithm_func(data)
        print(f"{algorithm_name} warmup completed!")
        return True
    except Exception as e:
        print(f"{algorithm_name} warmup failed: {e}")
        return False

def measure_latency(algorithm_func, data, algorithm_name, num_runs=50):
    """Measure inference latency for a causal discovery algorithm"""
    latencies = []
    
    print(f"Measuring latency for {algorithm_name} ({num_runs} runs)...")
    print(f"Data shape: {data.shape}")
    
    for i in range(num_runs):
        try:
            # Synchronize before timing
            start_time = time.time()
            
            # Run the algorithm
            result = algorithm_func(data)
            
            end_time = time.time()
            latency = (end_time - start_time) * 1000  # Convert to milliseconds
            latencies.append(latency)
            
            if (i + 1) % 10 == 0:
                print(f"Completed {i + 1}/{num_runs} runs...")
                
        except Exception as e:
            print(f"Error in run {i+1}: {e}")
            continue
    
    return latencies

def pc_algorithm(data):
    """PC algorithm wrapper"""
    return pc(data, alpha=0.05, indep_test=fisherz)

def fci_algorithm(data):
    """FCI algorithm wrapper"""
    return fci(data, alpha=0.05, indep_test=fisherz)

def cdnod_algorithm(data):
    """CDNOD algorithm wrapper"""
    # For CDNOD, we need to provide context indices
    # Let's use the first variable as context
    n_variables = data.shape[1]
    c_indx = np.array([0])  # Use first variable as context
    return cdnod(data, c_indx, alpha=0.05, indep_test='fisherz')

def print_statistics(latencies, algorithm_name):
    """Print detailed latency statistics"""
    if not latencies:
        print(f"No successful runs for {algorithm_name}")
        return
    
    print(f"\n{'='*60}")
    print(f"LATENCY TEST RESULTS - {algorithm_name}")
    print(f"{'='*60}")
    
    mean_latency = statistics.mean(latencies)
    median_latency = statistics.median(latencies)
    std_latency = statistics.stdev(latencies) if len(latencies) > 1 else 0
    min_latency = min(latencies)
    max_latency = max(latencies)
    
    print(f"Number of successful runs: {len(latencies)}")
    print(f"Mean latency: {mean_latency:.4f} ms")
    print(f"Median latency: {median_latency:.4f} ms")
    print(f"Standard deviation: {std_latency:.4f} ms")
    print(f"Min latency: {min_latency:.4f} ms")
    print(f"Max latency: {max_latency:.4f} ms")
    print(f"95th percentile: {np.percentile(latencies, 95):.4f} ms")
    print(f"99th percentile: {np.percentile(latencies, 99):.4f} ms")
    
    # Throughput calculation
    throughput = 1000 / mean_latency if mean_latency > 0 else 0
    print(f"Throughput: {throughput:.2f} inferences/second")
    
    print(f"{'='*60}")

def test_different_sample_sizes(n_variables=82, sample_sizes=[100, 200, 500, 1000]):
    """Test latency with different sample sizes"""
    algorithms = {
        'PC': pc_algorithm,
        'FCI': fci_algorithm,
        'CDNOD': cdnod_algorithm
    }
    
    results = {}
    
    print(f"\n{'='*60}")
    print("SAMPLE SIZE COMPARISON")
    print(f"{'='*60}")
    
    for sample_size in sample_sizes:
        print(f"\nTesting sample size: {sample_size}")
        data = generate_random_data(sample_size, n_variables, seed=42)
        
        for alg_name, alg_func in algorithms.items():
            print(f"\n  Testing {alg_name}...")
            
            # Warmup
            if warmup_algorithm(alg_func, data, alg_name):
                # Measure latency
                latencies = measure_latency(alg_func, data, alg_name, num_runs=20)
                
                if latencies:
                    mean_latency = statistics.mean(latencies)
                    throughput = 1000 / mean_latency
                    
                    if alg_name not in results:
                        results[alg_name] = {}
                    
                    results[alg_name][sample_size] = {
                        'mean_latency': mean_latency,
                        'throughput': throughput
                    }
                    
                    print(f"  {alg_name}: {mean_latency:.4f} ms, {throughput:.2f} inferences/sec")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Causal Discovery Algorithms Latency Test')
    parser.add_argument('--n_variables', type=int, default=82, 
                       help='Number of variables (dimensions)')
    parser.add_argument('--n_samples', type=int, default=500, 
                       help='Number of samples')
    parser.add_argument('--num_runs', type=int, default=50, 
                       help='Number of runs for latency measurement')
    parser.add_argument('--test_sample_sizes', action='store_true', 
                       help='Test different sample sizes')
    parser.add_argument('--seed', type=int, default=42, 
                       help='Random seed for data generation')
    
    args = parser.parse_args()
    
    print(f"Causal Discovery Algorithms Latency Test")
    print(f"Number of variables: {args.n_variables}")
    print(f"Number of samples: {args.n_samples}")
    print(f"Number of runs: {args.num_runs}")
    
    # Generate test data
    print(f"\nGenerating test data...")
    data = generate_random_data(args.n_samples, args.n_variables, seed=args.seed)
    print(f"Data shape: {data.shape}")
    
    # Define algorithms to test
    algorithms = {
        'PC': pc_algorithm,
        'FCI': fci_algorithm,
        'CDNOD': cdnod_algorithm
    }
    
    # Test each algorithm
    for alg_name, alg_func in algorithms.items():
        print(f"\n{'='*60}")
        print(f"Testing {alg_name} Algorithm")
        print(f"{'='*60}")
        
        # Warmup
        if warmup_algorithm(alg_func, data, alg_name):
            # Measure latency
            latencies = measure_latency(alg_func, data, alg_name, args.num_runs)
            
            # Print results
            print_statistics(latencies, alg_name)
        else:
            print(f"Skipping {alg_name} due to warmup failure")
    
    # Test different sample sizes if requested
    if args.test_sample_sizes:
        sample_sizes = [100, 200, 500, 1000]
        results = test_different_sample_sizes(args.n_variables, sample_sizes)
        
        print(f"\n{'='*60}")
        print("SAMPLE SIZE SUMMARY")
        print(f"{'='*60}")
        
        for alg_name in results:
            print(f"\n{alg_name} Algorithm:")
            print(f"{'Sample Size':<12} {'Latency (ms)':<15} {'Throughput (inferences/sec)':<25}")
            print(f"{'-'*60}")
            for sample_size, result in results[alg_name].items():
                print(f"{sample_size:<12} {result['mean_latency']:<15.4f} {result['throughput']:<25.2f}")

if __name__ == "__main__":
    main() 