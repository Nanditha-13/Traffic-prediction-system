#!/usr/bin/env python3

from pathlib import Path
import pandas as pd

# Test the exact route from your screenshot
origin = 'Devarabisahalli'
destination = 'Marthahalli'
date = '2025-09-30'
time = '14:35'

print(f"Testing prediction for: {origin} to {destination}")
print(f"Date: {date}, Time: {time}")
print()

# Map junction names to CSV keys
junction_mapping = {
    'Sarjapur Road Junction': 'bellandur',
    'Sobha Iris': 'shobha',    
    'Bellandur': 'bellandur',
    'Marthahalli': 'marthahalli',
    'Devarabisahalli': 'devarabisahalli',
    'Intel': 'intel'
}

origin_key = junction_mapping.get(origin, origin.lower().replace(' ', '_').replace('-', '_'))
destination_key = junction_mapping.get(destination, destination.lower().replace(' ', '_').replace('-', '_'))

print(f"Origin: {origin} -> {origin_key}")
print(f"Destination: {destination} -> {destination_key}")

# Check if it's weekend
from datetime import datetime
datetime_obj = datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M")
is_weekend = datetime_obj.weekday() >= 5
suffix = "31" if is_weekend else "29"

print(f"Is weekend: {is_weekend}")
print(f"Suffix: {suffix}")

# Route mapping
route_mapping = {
    'bellandur_to_intel': 'marthahalli-intel',
    'intel_to_bellandur': 'marthahalli-intel',
    'bellandur_to_marthahalli': 'bellandur-marthahalli',
    'marthahalli_to_bellandur': 'marthahalli-bellandur',
    'bellandur_to_shobha': 'bellandur-shobha',
    'shobha_to_bellandur': 'bellandur-shobha',
    'bellandur_to_devarabisahalli': 'bellandur-devarabisahalli',
    'devarabisahalli_to_bellandur': 'bellandur-devarabisahalli',
    'marthahalli_to_shobha': 'marthahalli-shobha',
    'shobha_to_marthahalli': 'marthahalli-shobha',
    'marthahalli_to_devarabisahalli': 'marthahalli-devarabisahalli',
    'devarabisahalli_to_marthahalli': 'marthahalli-devarabisahalli'
}

route_key = f"{origin_key}_to_{destination_key}"
file_pattern = route_mapping.get(route_key)
print(f"Route key: {route_key}")
print(f"File pattern: {file_pattern}")

# Look for matching files
DATA_DIR = Path('data')
matching_files = []

print(f"\nLooking for files with suffix {suffix}:")
for file_path in DATA_DIR.glob("*.csv"):
    if suffix in file_path.name:
        filename_lower = file_path.name.lower()
        print(f"Checking: {file_path.name}")
        
        # Use the mapped file pattern if available
        if file_pattern and file_pattern.lower() in filename_lower:
            matching_files.append(file_path)
            print(f"  + Found matching file: {file_path.name} for pattern {file_pattern}")
        else:
            # Fallback to original logic
            route_pattern1 = f"{origin_key.lower()}-{destination_key.lower()}"
            route_pattern2 = f"{destination_key.lower()}-{origin_key.lower()}"
            
            # Check for partial matches
            partial_match1 = origin_key.lower() in filename_lower and destination_key.lower() in filename_lower
            partial_match2 = destination_key.lower() in filename_lower and origin_key.lower() in filename_lower
            
            # Handle spelling variations
            origin_variations = [origin_key.lower()]
            dest_variations = [destination_key.lower()]
            
            if 'marthahalli' in origin_key.lower():
                origin_variations.append('marathahalli')
            if 'marthahalli' in destination_key.lower():
                dest_variations.append('marathahalli')
            
            for orig_var in origin_variations:
                for dest_var in dest_variations:
                    if orig_var in filename_lower and dest_var in filename_lower:
                        partial_match1 = True
                        break
                if partial_match1:
                    break
            
            if (route_pattern1 in filename_lower or route_pattern2 in filename_lower or partial_match1 or partial_match2):
                matching_files.append(file_path)
                print(f"  + Found matching file: {file_path.name} for route {origin_key} to {destination_key}")
            else:
                print(f"  - No match")

print(f"\nTotal matching files: {len(matching_files)}")

if matching_files:
    # Test loading the first file
    print(f"\nLoading first file: {matching_files[0].name}")
    df = pd.read_csv(matching_files[0])
    print(f"CSV shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Check if it has Time column
    if 'Time' in df.columns:
        print(f"Time column found! Sample values: {df['Time'].head().tolist()}")
        
        # Extract hour
        df['hour'] = df['Time'].astype(str).str.extract(r'^(\d{1,2})').astype(float).astype('Int64')
        print(f"Extracted hours: {df['hour'].unique()}")
        
        # Check for the specific hour (14)
        hour = 14
        hour_data = df[df['hour'] == hour]
        print(f"Data for hour {hour}: {len(hour_data)} rows")
        
        if not hour_data.empty:
            row = hour_data.iloc[0]
            print(f"Sample row data:")
            print(f"  Total Veh. (PCU): {row.get('Total Veh. (PCU)', 'N/A')}")
            print(f"  Total Veh. (No.): {row.get('Total Veh. (No.)', 'N/A')}")
    else:
        print("No Time column found!")
else:
    print("No matching files found!")
