#!/usr/bin/env python3

import pandas as pd

# Test hour extraction from the actual CSV file
df = pd.read_csv('data/(SL) RHS Marathahalli-Devarabisahalli 29.csv')
print(f"CSV shape: {df.shape}")
print(f"Time column sample: {df['Time'].head().tolist()}")

# Extract hour
df['hour'] = df['Time'].astype(str).str.extract(r'^(\d{1,2})').astype(float).astype('Int64')
print(f"Extracted hours: {df['hour'].unique()}")

# Check for hour 14
hour = 14
hour_data = df[df['hour'] == hour]
print(f"Data for hour {hour}: {len(hour_data)} rows")

if not hour_data.empty:
    row = hour_data.iloc[0]
    print(f"Row data for hour {hour}:")
    print(f"  Time: {row['Time']}")
    print(f"  Total Veh. (PCU): {row['Total Veh. (PCU)']}")
    print(f"  Total Veh. (No.): {row['Total Veh. (No.)']}")
    
    # Calculate future prediction
    base_pcu = float(row['Total Veh. (PCU)'])
    target_year = 2025
    years_ahead = target_year - 2013
    annual_growth_rate = 0.05
    growth_factor = (1 + annual_growth_rate) ** years_ahead
    time_multiplier = 1.8  # Daytime multiplier
    predicted_pcu = base_pcu * growth_factor * time_multiplier
    
    print(f"\nFuture prediction calculation:")
    print(f"  Base PCU: {base_pcu}")
    print(f"  Years ahead: {years_ahead}")
    print(f"  Growth factor: {growth_factor:.2f}")
    print(f"  Time multiplier: {time_multiplier}")
    print(f"  Predicted PCU: {predicted_pcu:.2f}")
else:
    print(f"No data found for hour {hour}")
    print(f"Available hours: {sorted(df['hour'].dropna().unique())}")