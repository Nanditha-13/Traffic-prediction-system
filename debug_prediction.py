import logging
import sys
import os

# Add current directory to path
sys.path.append(os.getcwd())

# Set up logging to suppress warnings
logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')

# Import the functions we need
try:
    from app import _map_junction_name_to_csv_key, _map_future_date_to_2013, _parse_time_flexible
    from pathlib import Path
    import pandas as pd
    print("✅ Imports successful")
except Exception as e:
    print(f"❌ Import error: {e}")
    sys.exit(1)

# Test the exact parameters from your screenshot
origin = 'Sarjapur Road Junction'
destination = 'Sobha Iris'
date = '2013-08-31'
time = '09:00 AM'

print("=== DEBUGGING PREDICTION ===")
print(f"Input parameters:")
print(f"  Origin: {origin}")
print(f"  Destination: {destination}")
print(f"  Date: {date}")
print(f"  Time: {time}")
print()

# Step 1: Map junction names
origin_key = _map_junction_name_to_csv_key(origin)
destination_key = _map_junction_name_to_csv_key(destination)
print(f"Step 1 - Junction mapping:")
print(f"  {origin} -> {origin_key}")
print(f"  {destination} -> {destination_key}")
print()

# Step 2: Parse date and time
datetime_obj = _parse_time_flexible(date, time)
hour = datetime_obj.hour
day_of_week = datetime_obj.weekday()
is_weekend = day_of_week >= 5
print(f"Step 2 - Date/time parsing:")
print(f"  Parsed datetime: {datetime_obj}")
print(f"  Hour: {hour}")
print(f"  Day of week: {day_of_week} ({'weekend' if is_weekend else 'weekday'})")
print()

# Step 3: Map future date to 2013
mapped_date = _map_future_date_to_2013(date)
print(f"Step 3 - Date mapping:")
print(f"  {date} -> {mapped_date}")
print()

# Step 4: Look for matching files
DATA_DIR = Path('data')
suffix = "31" if is_weekend else "29"
print(f"Step 4 - File search:")
print(f"  Looking for files with suffix: {suffix}")
print(f"  Route pattern: {origin_key.lower()}-{destination_key.lower()}")

matching_files = []
for file_path in DATA_DIR.glob("*.csv"):
    if suffix in file_path.name:
        filename_lower = file_path.name.lower()
        route_pattern1 = f"{origin_key.lower()}-{destination_key.lower()}"
        route_pattern2 = f"{destination_key.lower()}-{origin_key.lower()}"
        
        print(f"  Checking: {file_path.name}")
        print(f"    Patterns: {route_pattern1}, {route_pattern2}")
        
        if (route_pattern1 in filename_lower or route_pattern2 in filename_lower):
            matching_files.append(file_path)
            print(f"    ✅ MATCH!")
        else:
            print(f"    ❌ No match")

print(f"  Found {len(matching_files)} matching files")
print()

# Step 5: Load and process CSV data
if matching_files:
    csv_file = matching_files[0]
    print(f"Step 5 - Loading CSV data:")
    print(f"  File: {csv_file.name}")
    
    df = pd.read_csv(csv_file)
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    
    # Extract hour
    if 'Time' in df.columns:
        df['hour'] = df['Time'].astype(str).str.extract(r'^(\d{1,2})').astype(float).astype('Int64')
        print(f"  Extracted hours: {df['hour'].unique()}")
    else:
        df['hour'] = 0
        print("  No 'Time' column found")
    
    # Filter for the specific hour
    hour_data = df[df['hour'] == hour]
    print(f"  Looking for hour {hour}, found {len(hour_data)} rows")
    
    if not hour_data.empty:
        row = hour_data.iloc[0]
        print(f"  ✅ Found data for hour {hour}:")
        print(f"    Time: {row['Time']}")
        print(f"    Total Veh. (No.): {row['Total Veh. (No.)']}")
        print(f"    Total Veh. (PCU): {row['Total Veh. (PCU)']}")
    else:
        print(f"  ❌ No data found for hour {hour}")
else:
    print("Step 5 - No matching files found!")
