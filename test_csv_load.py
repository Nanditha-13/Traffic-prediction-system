import pandas as pd
from pathlib import Path

# Load the CSV file that should be matched
csv_file = Path('data/(ML) Bellandur-Shobha 31.csv')
print(f"Loading file: {csv_file}")

if csv_file.exists():
    df = pd.read_csv(csv_file)
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"First few rows:")
    print(df.head())
    
    # Check if there's data for hour 9 (9 AM)
    if 'Hour' in df.columns:
        hour_9_data = df[df['Hour'] == 9]
        print(f"\nData for hour 9:")
        print(hour_9_data)
        
        if not hour_9_data.empty:
            # Check for vehicle columns
            vehicle_cols = [col for col in df.columns if any(vehicle in col.lower() for vehicle in ['two', 'car', 'auto', 'bus', 'lcv', 'axle'])]
            print(f"\nVehicle columns: {vehicle_cols}")
            
            # Calculate total vehicles and PCU
            total_vehicles = hour_9_data[vehicle_cols].sum().sum() if vehicle_cols else 0
            print(f"Total vehicles: {total_vehicles}")
            
            # Calculate PCU (assuming PCU factors)
            pcu_factors = {
                'Two Wheelers': 0.5,
                'Cars/Vans/Jeeps': 1.0,
                'Auto Rickshaws': 1.0,
                'Mini Bus': 2.0,
                'LCV': 2.0,
                '2 Axle': 2.0,
                '3 Axle': 3.0
            }
            
            total_pcu = 0
            for col in vehicle_cols:
                if col in pcu_factors:
                    total_pcu += hour_9_data[col].sum() * pcu_factors[col]
            
            print(f"Total PCU: {total_pcu}")
        else:
            print("No data found for hour 9")
    else:
        print("No 'Hour' column found")
else:
    print("File does not exist")
