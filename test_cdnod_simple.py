import numpy as np
import time
import statistics
from causallearn.search.ConstraintBased.CDNOD import cdnod

def test_cdnod_simple():
    """Test CDNOD with simpler data format"""
    print("Testing CDNOD algorithm with simple data...")
    
    # Generate simple test data
    n_samples, n_variables = 100, 82
    data = np.random.randn(n_samples, n_variables)
    
    # Create context index as a simple array
    c_indx = np.arange(n_samples)
    
    print(f"Data shape: {data.shape}")
    print(f"Context index shape: {c_indx.shape}")
    
    # Try different approaches
    approaches = [
        ("Simple array", c_indx),
        ("Reshaped array", c_indx.reshape(-1, 1)),
        ("Float array", c_indx.astype(float)),
    ]
    
    for name, context in approaches:
        print(f"\nTrying {name} approach...")
        try:
            start_time = time.time()
            result = cdnod(data, context, alpha=0.05, indep_test='fisherz', verbose=False)
            end_time = time.time()
            latency = (end_time - start_time) * 1000
            print(f"Success! Latency: {latency:.4f} ms")
            return latency
        except Exception as e:
            print(f"Failed: {e}")
            continue
    
    print("All approaches failed")
    return None

if __name__ == "__main__":
    test_cdnod_simple() 