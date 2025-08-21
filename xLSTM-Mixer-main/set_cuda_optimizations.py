#!/usr/bin/env python3
"""
CUDA optimization script to set tensor core precision and other performance settings
"""
import torch
import os

def set_cuda_optimizations():
    """Set CUDA optimizations for better performance"""
    
    # Enable Tensor Core utilization for A100 GPUs
    if torch.cuda.is_available():
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        
        # Set matmul precision for Tensor Cores
        torch.set_float32_matmul_precision('high')  # Use 'medium' or 'high' for Tensor Cores
        print("✅ Set float32 matmul precision to 'high' for Tensor Core utilization")
        
        # Enable cudnn benchmarking for consistent input sizes
        torch.backends.cudnn.benchmark = True
        print("✅ Enabled cuDNN benchmark mode")
        
        # Enable cudnn deterministic for reproducible results (optional)
        # torch.backends.cudnn.deterministic = True
        
        # Optimize memory allocation
        torch.cuda.empty_cache()
        print("✅ Cleared CUDA cache")
        
        # Print GPU memory info
        memory_allocated = torch.cuda.memory_allocated(0) / 1024**3  # GB
        memory_reserved = torch.cuda.memory_reserved(0) / 1024**3   # GB
        print(f"GPU Memory - Allocated: {memory_allocated:.2f} GB, Reserved: {memory_reserved:.2f} GB")
        
    else:
        print("❌ CUDA not available")

if __name__ == "__main__":
    set_cuda_optimizations()