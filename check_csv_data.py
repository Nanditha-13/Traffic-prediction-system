#!/usr/bin/env python3

import pandas as pd
from pathlib import Path

# Load the specific file that should be found
file_path = Path('data/(SL) RHS Marathahalli-Devarabisahalli 29.csv')
print(f"Loading file: {file_path.name}")

df = pd.read_csv(file_path)
print(f"CSV shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# Check Time column
if 'Time' in df.columns:
    print(f"\nTime column found!")
    print(f"Sample time values: {df['Time'].head().tolist()}")
    
    # Extract hour
    df['hour'] = df['Time'].astype(str).str.extract(r'^(\d{1,2})').astype(float).astype('Int64')
    print(f"Extracted hours: {df['hour'].unique()}")
    
    # Check for hour 14 (2 PM)
    hour = 14
    hour_data = df[df['hour'] == hour]
    print(f"\nData for hour {hour}: {len(hour_data)} rows")
    
    if not hour_data.empty:
        row = hour_data.iloc[0]
        print(f"\nSample row data for hour {hour}:")
        print(f"  Time: {row.get('Time', 'N/A')}")
        print(f"  Total Veh. (PCU): {row.get('Total Veh. (PCU)', 'N/A')}")
        print(f"  Total Veh. (No.): {row.get('Total Veh. (No.)', 'N/A')}")
        
        # Show all vehicle columns
        vehicle_cols = ['Two Wheelers', 'Auto Rickshaws', 'Cars/Vans/Jeeps', 'City Bus', 
                       'Long Distance Bus', 'Institutional/Company Bus', 'Mini Bus', 'LCV',
                       '2 Axle', '3 Axle', 'Multi Axle', 'Tractor', 'Cycles', 'Bullock Cart', 'Animal Drawn / Others']
        
        print(f"\nVehicle breakdown for hour {hour}:")
        for col in vehicle_cols:
            if col in df.columns:
                count = row.get(col, 0)
                print(f"  {col}: {count}")
    else:
        print(f"No data found for hour {hour}")
        
        # Show what hours are available
        print(f"Available hours: {sorted(df['hour'].dropna().unique())}")
else:
    print("No Time column found!")
    print(f"Available columns: {list(df.columns)}")
