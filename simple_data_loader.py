#!/usr/bin/env python3
"""
简单的数据加载示例
"""

import h5py
import numpy as np
import torch
from pathlib import Path

def load_hdf5_data(hdf5_path):
    """加载HDF5文件数据"""
    print(f"Loading HDF5 file: {hdf5_path}")
    
    with h5py.File(hdf5_path, 'r') as f:
        # 获取所有demo名称
        demo_names = list(f['data'].keys())
        print(f"Found {len(demo_names)} demos")
        
        # 加载第一个demo的数据
        first_demo = demo_names[0]
        demo_path = f"data/{first_demo}"
        
        data = {}
        
        # 加载观测数据
        if 'obs' in f[demo_path]:
            obs_keys = list(f[demo_path]['obs'].keys())
            print(f"Observation keys: {obs_keys}")
            
            data['obs'] = {}
            for key in obs_keys:
                obs_data = f[demo_path]['obs'][key][:]
                data['obs'][key] = obs_data
                print(f"  {key}: shape {obs_data.shape}, dtype {obs_data.dtype}")
        
        # 加载动作数据
        if 'actions' in f[demo_path]:
            actions = f[demo_path]['actions'][:]
            data['actions'] = actions
            print(f"Actions: shape {actions.shape}, dtype {actions.dtype}")
        
        # 加载状态数据
        if 'states' in f[demo_path]:
            states = f[demo_path]['states'][:]
            data['states'] = states
            print(f"States: shape {states.shape}, dtype {states.dtype}")
        
        return data

def load_torch_data(data_path):
    """加载PyTorch格式的数据"""
    print(f"Loading PyTorch data from: {data_path}")
    
    data_path = Path(data_path)
    data = {}
    
    # 加载状态数据
    if (data_path / "states.pth").exists():
        states = torch.load(data_path / "states.pth")
        data['states'] = states
        print(f"States: shape {states.shape}, dtype {states.dtype}")
    
    # 加载动作数据
    if (data_path / "actions.pth").exists():
        actions = torch.load(data_path / "actions.pth")
        data['actions'] = actions
        print(f"Actions: shape {actions.shape}, dtype {actions.dtype}")
    
    return data

if __name__ == "__main__":
    # 加载HDF5数据
    print("=" * 50)
    print("Loading HDF5 data")
    print("=" * 50)
    
    hdf5_path = "/mnt/data1/minghao/robomimic/can/ph/image.hdf5"
    try:
        hdf5_data = load_hdf5_data(hdf5_path)
        print("HDF5 data loaded successfully!")
    except Exception as e:
        print(f"Error loading HDF5 data: {e}")
    
    # 加载PyTorch数据
    print("\n" + "=" * 50)
    print("Loading PyTorch data")
    print("=" * 50)
    
    torch_paths = [
        "data/pusht_dataset",
        "data/point_maze",
        "data/wall_single"
    ]
    
    for path in torch_paths:
        try:
            torch_data = load_torch_data(path)
            if torch_data:
                print(f"Successfully loaded data from {path}")
                break
        except Exception as e:
            print(f"Could not load from {path}: {e}") 