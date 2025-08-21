#!/usr/bin/env python3
"""
Setup script for CDS API configuration
This script helps users set up the CDS API key for downloading ERA5 data.
"""

import os
import sys

def setup_cds_api():
    """
    Guide users through setting up CDS API access
    """
    print("=" * 60)
    print("CDS API SETUP FOR ERA5 DATA DOWNLOAD")
    print("=" * 60)
    print()
    print("To download ERA5 data, you need to:")
    print("1. Register at the Climate Data Store (CDS)")
    print("2. Get your API key")
    print("3. Configure the API key on your system")
    print()
    
    # Check if .cdsapirc already exists
    cds_config_path = os.path.expanduser("~/.cdsapirc")
    
    if os.path.exists(cds_config_path):
        print(f"✓ CDS API configuration file found at: {cds_config_path}")
        print("You can proceed with the ERA5 analysis.")
        return True
    else:
        print("✗ CDS API configuration file not found.")
        print()
        print("Please follow these steps:")
        print()
        print("1. Go to: https://cds.climate.copernicus.eu/user/register")
        print("   Register for a free account")
        print()
        print("2. After registration, go to: https://cds.climate.copernicus.eu/api-how-to")
        print("   Copy your API key")
        print()
        print("3. Create the configuration file by running:")
        print("   mkdir -p ~/.cdsapirc")
        print("   echo 'url: https://cds.climate.copernicus.eu/api/v2' > ~/.cdsapirc")
        print("   echo 'key: YOUR_API_KEY_HERE' >> ~/.cdsapirc")
        print()
        print("   Replace 'YOUR_API_KEY_HERE' with your actual API key")
        print()
        print("4. Set proper permissions:")
        print("   chmod 600 ~/.cdsapirc")
        print()
        
        # Offer to create the file interactively
        create_config = input("Would you like to create the configuration file now? (y/n): ").lower().strip()
        
        if create_config == 'y':
            api_key = input("Please enter your CDS API key: ").strip()
            
            if api_key:
                try:
                    with open(cds_config_path, 'w') as f:
                        f.write(f"url: https://cds.climate.copernicus.eu/api/v2\n")
                        f.write(f"key: {api_key}\n")
                    
                    # Set proper permissions
                    os.chmod(cds_config_path, 0o600)
                    
                    print(f"✓ Configuration file created at: {cds_config_path}")
                    print("✓ Permissions set correctly")
                    print("You can now proceed with the ERA5 analysis.")
                    return True
                except Exception as e:
                    print(f"Error creating configuration file: {e}")
                    return False
            else:
                print("No API key provided. Please set up the configuration manually.")
                return False
        else:
            print("Please set up the CDS API configuration manually before running the analysis.")
            return False

def test_cds_connection():
    """
    Test the CDS API connection
    """
    try:
        import cdsapi
        c = cdsapi.Client()
        print("✓ CDS API connection successful!")
        return True
    except Exception as e:
        print(f"✗ CDS API connection failed: {e}")
        return False

if __name__ == "__main__":
    print("ERA5 Data Analysis Setup")
    print("=" * 30)
    
    if setup_cds_api():
        print("\nTesting CDS API connection...")
        if test_cds_connection():
            print("\n✓ Setup completed successfully!")
            print("You can now run the ERA5 analysis script.")
        else:
            print("\n✗ Setup incomplete. Please check your API key and try again.")
    else:
        print("\n✗ Setup incomplete. Please configure the CDS API manually.") 