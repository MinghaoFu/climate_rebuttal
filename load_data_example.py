#!/usr/bin/env python3
"""
数据加载示例 - 展示如何加载HDF5文件和其他数据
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
        
        # 加载奖励数据
        if 'rewards' in f[demo_path]:
            rewards = f[demo_path]['rewards'][:]
            data['rewards'] = rewards
            print(f"Rewards: shape {rewards.shape}, dtype {rewards.dtype}")
        
        # 加载完成标志
        if 'dones' in f[demo_path]:
            dones = f[demo_path]['dones'][:]
            data['dones'] = dones
            print(f"Dones: shape {dones.shape}, dtype {dones.dtype}")
        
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
    
    # 加载相对动作数据
    if (data_path / "rel_actions.pth").exists():
        rel_actions = torch.load(data_path / "rel_actions.pth")
        data['rel_actions'] = rel_actions
        print(f"Relative actions: shape {rel_actions.shape}, dtype {rel_actions.dtype}")
    
    # 加载序列长度
    if (data_path / "seq_lengths.pth").exists():
        seq_lengths = torch.load(data_path / "seq_lengths.pth")
        data['seq_lengths'] = seq_lengths
        print(f"Sequence lengths: shape {seq_lengths.shape}, dtype {seq_lengths.dtype}")
    
    return data

def load_robomimic_style_data(hdf5_path):
    """使用robomimic风格加载数据"""
    print(f"Loading robomimic-style data from: {hdf5_path}")
    
    with h5py.File(hdf5_path, 'r') as f:
        demo_names = list(f['data'].keys())
        print(f"Found {len(demo_names)} demos")
        
        # 收集所有可用的键
        all_keys = set()
        for demo in demo_names[:3]:  # 只检查前3个demo
            demo_path = f"data/{demo}"
            if 'obs' in f[demo_path]:
                obs_keys = list(f[demo_path]['obs'].keys())
                all_keys.update(obs_keys)
        
        print(f"All available observation keys: {list(all_keys)}")
        
        # 加载所有demo的数据
        all_data = {}
        for demo in demo_names[:5]:  # 只加载前5个demo
            demo_path = f"data/{demo}"
            all_data[demo] = {}
            
            # 加载观测数据
            if 'obs' in f[demo_path]:
                all_data[demo]['obs'] = {}
                for key in all_keys:
                    if key in f[demo_path]['obs']:
                        all_data[demo]['obs'][key] = f[demo_path]['obs'][key][:]
            
            # 加载其他数据
            for key in ['actions', 'states', 'rewards', 'dones']:
                if key in f[demo_path]:
                    all_data[demo][key] = f[demo_path][key][:]
        
        return all_data

def main():
    """主函数 - 展示不同的数据加载方法"""
    
    # 1. 加载HDF5文件
    print("=" * 50)
    print("1. Loading HDF5 file")
    print("=" * 50)
    
    hdf5_path = "/mnt/data1/minghao/robomimic/can/ph/image.hdf5"
    try:
        hdf5_data = load_hdf5_data(hdf5_path)
        print("HDF5 data loaded successfully!")
    except Exception as e:
        print(f"Error loading HDF5 data: {e}")
    
    # 2. 加载PyTorch格式数据
    print("\n" + "=" * 50)
    print("2. Loading PyTorch data")
    print("=" * 50)
    
    # 尝试加载不同路径的数据
    torch_paths = [
        "/mnt/data1/minghao/robomimic/can/ph/data",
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
    
    # 3. 使用robomimic风格加载数据
    print("\n" + "=" * 50)
    print("3. Loading robomimic-style data")
    print("=" * 50)
    
    try:
        robomimic_data = load_robomimic_style_data(hdf5_path)
        print("Robomimic-style data loaded successfully!")
    except Exception as e:
        print(f"Error loading robomimic-style data: {e}")

if __name__ == "__main__":
    main() 