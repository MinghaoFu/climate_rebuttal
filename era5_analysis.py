#!/usr/bin/env python3
"""
ERA5 Data Analysis Script
Downloads ERA5 reanalysis data, analyzes variability, and saves in required format.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
import cdsapi
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class ERA5Analyzer:
    def __init__(self, output_dir="era5_data"):
        """
        Initialize ERA5 analyzer
        
        Args:
            output_dir (str): Directory to save downloaded data and analysis
        """
        self.output_dir = output_dir
        self.cds = cdsapi.Client()
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "raw"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "processed"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
        
        print(f"ERA5 Analyzer initialized. Output directory: {output_dir}")
    
    def download_era5_data(self, year_start=2020, year_end=2023, 
                          variables=['2m_temperature', 'total_precipitation'],
                          area=[90, -180, -90, 180]):
        """
        Download ERA5 reanalysis data
        
        Args:
            year_start (int): Start year for data download
            year_end (int): End year for data download
            variables (list): List of variables to download
            area (list): [North, West, South, East] bounding box
        """
        print("Starting ERA5 data download...")
        
        for year in range(year_start, year_end + 1):
            print(f"Downloading data for year {year}...")
            
            # Download temperature data
            if '2m_temperature' in variables:
                self._download_variable(year, '2m_temperature', area)
            
            # Download precipitation data
            if 'total_precipitation' in variables:
                self._download_variable(year, 'total_precipitation', area)
        
        print("Download completed!")
    
    def _download_variable(self, year, variable, area):
        """Download specific variable for a year"""
        filename = f"{variable}_{year}.nc"
        filepath = os.path.join(self.output_dir, "raw", filename)
        
        if os.path.exists(filepath):
            print(f"File {filename} already exists, skipping...")
            return
        
        try:
            self.cds.retrieve(
                'reanalysis-era5-single-levels',
                {
                    'product_type': 'reanalysis',
                    'variable': variable,
                    'year': str(year),
                    'month': [f"{i:02d}" for i in range(1, 13)],
                    'day': [f"{i:02d}" for i in range(1, 32)],
                    'time': [f"{i:02d}:00" for i in range(24)],
                    'area': area,
                    'format': 'netcdf',
                },
                filepath
            )
            print(f"Downloaded {filename}")
        except Exception as e:
            print(f"Error downloading {filename}: {e}")
    
    def load_and_combine_data(self):
        """Load and combine all downloaded ERA5 data"""
        print("Loading and combining ERA5 data...")
        
        raw_dir = os.path.join(self.output_dir, "raw")
        nc_files = [f for f in os.listdir(raw_dir) if f.endswith('.nc')]
        
        if not nc_files:
            raise ValueError("No .nc files found in raw directory")
        
        # Load all datasets
        datasets = []
        for file in sorted(nc_files):
            filepath = os.path.join(raw_dir, file)
            ds = xr.open_dataset(filepath)
            datasets.append(ds)
        
        # Combine datasets
        combined_ds = xr.concat(datasets, dim='time')
        combined_ds = combined_ds.sortby('time')
        
        print(f"Combined dataset shape: {combined_ds.dims}")
        print(f"Time range: {combined_ds.time.min().values} to {combined_ds.time.max().values}")
        
        return combined_ds
    
    def analyze_variability(self, ds):
        """
        Analyze temporal variability of the data
        
        Args:
            ds (xarray.Dataset): Combined ERA5 dataset
        """
        print("Analyzing temporal variability...")
        
        # Get variables
        variables = list(ds.data_vars.keys())
        print(f"Available variables: {variables}")
        
        # Select a random region for analysis
        if 't2m' in ds.data_vars:  # 2m temperature
            temp_var = 't2m'
        elif '2t' in ds.data_vars:
            temp_var = '2t'
        else:
            temp_var = variables[0]
        
        # Select a random point for analysis
        lat_idx = len(ds.latitude) // 2
        lon_idx = len(ds.longitude) // 2
        
        # Extract time series for the selected point
        if temp_var in ds.data_vars:
            temp_ts = ds[temp_var].isel(latitude=lat_idx, longitude=lon_idx)
            lat_val = ds.latitude.isel(latitude=lat_idx).values
            lon_val = ds.longitude.isel(longitude=lon_idx).values
            
            print(f"Analyzing temperature at lat={lat_val:.2f}, lon={lon_val:.2f}")
            
            # Calculate statistics
            mean_temp = temp_ts.mean().values
            std_temp = temp_ts.std().values
            min_temp = temp_ts.min().values
            max_temp = temp_ts.max().values
            
            print(f"Temperature Statistics:")
            print(f"  Mean: {mean_temp:.2f} K")
            print(f"  Std: {std_temp:.2f} K")
            print(f"  Min: {min_temp:.2f} K")
            print(f"  Max: {max_temp:.2f} K")
            
            # Plot temperature time series
            self._plot_temperature_series(temp_ts, lat_val, lon_val)
            
            return temp_ts, lat_val, lon_val
        
        return None, None, None
    
    def _plot_temperature_series(self, temp_ts, lat, lon):
        """Plot temperature time series"""
        plt.figure(figsize=(15, 8))
        
        # Convert to pandas for easier plotting
        temp_df = temp_ts.to_dataframe()
        
        plt.plot(temp_df.index, temp_df.iloc[:, 0], linewidth=0.5, alpha=0.7)
        plt.title(f'Temperature Time Series at ({lat:.2f}°N, {lon:.2f}°E)', fontsize=14)
        plt.xlabel('Time', fontsize=12)
        plt.ylabel('Temperature (K)', fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # Add statistics as text
        stats_text = f'Mean: {temp_df.iloc[:, 0].mean():.2f} K\n'
        stats_text += f'Std: {temp_df.iloc[:, 0].std():.2f} K\n'
        stats_text += f'Min: {temp_df.iloc[:, 0].min():.2f} K\n'
        stats_text += f'Max: {temp_df.iloc[:, 0].max():.2f} K'
        
        plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plot_path = os.path.join(self.output_dir, "plots", "temperature_timeseries.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Temperature plot saved to: {plot_path}")
    
    def organize_data_shape(self, ds):
        """
        Organize data into (time_steps, dimension) shape and save as npy files
        
        Args:
            ds (xarray.Dataset): Combined ERA5 dataset
        """
        print("Organizing data into required shape...")
        
        processed_dir = os.path.join(self.output_dir, "processed")
        
        for var_name in ds.data_vars:
            print(f"Processing variable: {var_name}")
            
            # Get variable data
            var_data = ds[var_name]
            
            # Reshape to (time_steps, lat*lon)
            # First, stack latitude and longitude
            var_stacked = var_data.stack(space=['latitude', 'longitude'])
            
            # Convert to numpy array with shape (time_steps, space_dimension)
            var_array = var_stacked.values
            
            # Get dimensions info
            time_steps = var_array.shape[0]
            space_dim = var_array.shape[1]
            
            print(f"  Shape: ({time_steps}, {space_dim})")
            print(f"  Time steps: {time_steps}")
            print(f"  Space dimension: {space_dim}")
            
            # Save as npy file
            output_file = os.path.join(processed_dir, f"{var_name}.npy")
            np.save(output_file, var_array)
            print(f"  Saved to: {output_file}")
            
            # Also save metadata
            metadata = {
                'variable': var_name,
                'time_steps': time_steps,
                'space_dimension': space_dim,
                'latitude_points': len(ds.latitude),
                'longitude_points': len(ds.longitude),
                'time_range': [str(ds.time.min().values), str(ds.time.max().values)],
                'latitude_range': [float(ds.latitude.min()), float(ds.latitude.max())],
                'longitude_range': [float(ds.longitude.min()), float(ds.longitude.max())]
            }
            
            metadata_file = os.path.join(processed_dir, f"{var_name}_metadata.txt")
            with open(metadata_file, 'w') as f:
                for key, value in metadata.items():
                    f.write(f"{key}: {value}\n")
            
            print(f"  Metadata saved to: {metadata_file}")
    
    def run_complete_analysis(self, year_start=2020, year_end=2023):
        """
        Run complete ERA5 analysis pipeline
        
        Args:
            year_start (int): Start year for data download
            year_end (int): End year for data download
        """
        print("=" * 50)
        print("ERA5 COMPLETE ANALYSIS PIPELINE")
        print("=" * 50)
        
        # Step 1: Download data
        print("\n1. DOWNLOADING ERA5 DATA")
        print("-" * 30)
        self.download_era5_data(year_start, year_end)
        
        # Step 2: Load and combine data
        print("\n2. LOADING AND COMBINING DATA")
        print("-" * 30)
        ds = self.load_and_combine_data()
        
        # Step 3: Analyze variability
        print("\n3. ANALYZING VARIABILITY")
        print("-" * 30)
        temp_ts, lat, lon = self.analyze_variability(ds)
        
        # Step 4: Organize data shape
        print("\n4. ORGANIZING DATA SHAPE")
        print("-" * 30)
        self.organize_data_shape(ds)
        
        print("\n" + "=" * 50)
        print("ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 50)
        print(f"Results saved in: {self.output_dir}")
        print(f"  - Raw data: {self.output_dir}/raw/")
        print(f"  - Processed data: {self.output_dir}/processed/")
        print(f"  - Plots: {self.output_dir}/plots/")

def main():
    """Main function to run ERA5 analysis"""
    # Initialize analyzer
    analyzer = ERA5Analyzer(output_dir="era5_data")
    
    # Run complete analysis
    # You can modify the year range as needed
    analyzer.run_complete_analysis(year_start=2022, year_end=2023)

if __name__ == "__main__":
    main() 