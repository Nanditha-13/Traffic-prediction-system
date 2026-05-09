"""
MINIMAL 24-Hour Traffic Profiles: Line plots showing PCU patterns by hour
Simple, focused code for Anaconda - Generates exactly what you requested
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def main():
    """Generate 24-Hour Traffic Profiles: Line plots showing PCU patterns by hour"""
    
    print("Loading traffic data...")
    
    # Load all CSV files from data directory
    data_dir = Path("data")
    all_data = []
    
    for csv_file in data_dir.glob("*.csv"):
        try:
            # Read CSV with error handling for malformed data
            df = pd.read_csv(csv_file, on_bad_lines='skip', encoding='utf-8')
            
            # Skip if no data or missing required columns
            if df.empty or 'Time' not in df.columns or 'Total Veh. (PCU)' not in df.columns:
                print(f"Skipping {csv_file.name}: Missing required columns")
                continue
            
            # Extract hour from Time column (e.g., "8:00-9:00" -> 8)
            df['hour'] = pd.to_numeric(df['Time'].str.extract(r'(\d+):')[0], errors='coerce')
            
            # Determine if weekend or weekday
            is_weekend = '31' in csv_file.name  # 31st = weekend, 29th = weekday
            
            # Add metadata
            df['is_weekend'] = is_weekend
            df['day_type'] = 'Weekend' if is_weekend else 'Weekday'
            
            # Clean data - remove rows with missing PCU values or invalid hours
            df = df.dropna(subset=['Total Veh. (PCU)', 'hour'])
            df = df[df['Total Veh. (PCU)'] > 0]  # Remove zero PCU values
            df = df[df['hour'].between(0, 23)]  # Only valid hours
            
            if not df.empty:
                all_data.append(df)
                print(f"Successfully loaded {csv_file.name}: {len(df)} records")
                
        except Exception as e:
            print(f"Error loading {csv_file.name}: {e}")
            continue
    
    if not all_data:
        print("No data loaded successfully!")
        return
    
    # Combine all data
    
    data = pd.concat(all_data, ignore_index=True)
    print(f"Successfully loaded {len(data)} records from {len(all_data)} files")
    
    # Additional data validation
    print(f"Data validation:")
    print(f"- Total records: {len(data)}")
    print(f"- Unique hours: {sorted(data['hour'].unique())}")
    print(f"- PCU range: {data['Total Veh. (PCU)'].min():.1f} to {data['Total Veh. (PCU)'].max():.1f}")
    print(f"- Weekday records: {len(data[data['is_weekend'] == False])}")
    print(f"- Weekend records: {len(data[data['is_weekend'] == True])}")
    
    # Create the main plot
    plt.figure(figsize=(15, 8))
    
    # Calculate average PCU by hour for all data
    hourly_avg = data.groupby('hour')['Total Veh. (PCU)'].mean()
    
    # Check if we have data to plot
    if hourly_avg.empty:
        print("No valid data to plot!")
        return
    
    # Create the line plot
    plt.plot(hourly_avg.index, hourly_avg.values, 
            marker='o', linewidth=3, markersize=8, 
            color='#2E86AB', label='Average PCU')
    
    # Add peak hour annotation
    peak_hour = hourly_avg.idxmax()
    peak_pcu = hourly_avg.max()
    plt.annotate(f'Peak: {peak_hour}:00\nPCU: {peak_pcu:.1f}', 
                xy=(peak_hour, peak_pcu), 
                xytext=(peak_hour + 2, peak_pcu + 50),
                arrowprops=dict(arrowstyle='->', color='red', lw=2),
                fontsize=12, ha='center',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    # Customize the plot
    plt.title('24-Hour Traffic Profile: PCU Patterns by Hour', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Hour of Day', fontsize=14, fontweight='bold')
    plt.ylabel('Average PCU (Passenger Car Units)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    
    # Set x-axis ticks for all hours
    plt.xticks(range(0, 24), [f'{h:02d}:00' for h in range(24)], rotation=45)
    plt.xlim(-0.5, 23.5)
    
    # Add background colors for different time periods
    plt.axvspan(6, 10, alpha=0.1, color='orange', label='Morning Rush (6-10)')
    plt.axvspan(17, 21, alpha=0.1, color='red', label='Evening Rush (17-21)')
    plt.axvspan(22, 6, alpha=0.1, color='blue', label='Night Period (22-6)')
    
    plt.legend(loc='upper right')
    plt.tight_layout()
    
    # Save the main graph
    plt.savefig('24_hour_traffic_profile.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.savefig('24_hour_traffic_profile.pdf', bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print("Main graph saved as '24_hour_traffic_profile.png' and '24_hour_traffic_profile.pdf'")
    
    plt.show()
    
    # Print statistics
    print(f"\n=== TRAFFIC STATISTICS ===")
    print(f"Peak Hour: {peak_hour}:00")
    print(f"Peak PCU: {peak_pcu:.1f}")
    print(f"Average PCU: {hourly_avg.mean():.1f}")
    print(f"Minimum PCU: {hourly_avg.min():.1f} (Hour: {hourly_avg.idxmin()}:00)")
    
    # Additional analysis: Weekday vs Weekend
    print(f"\n=== WEEKDAY VS WEEKEND ===")
    weekday_data = data[data['is_weekend'] == False]
    weekend_data = data[data['is_weekend'] == True]
    
    weekday_hourly = weekday_data.groupby('hour')['Total Veh. (PCU)'].mean()
    weekend_hourly = weekend_data.groupby('hour')['Total Veh. (PCU)'].mean()
    
    print(f"Weekday Peak: {weekday_hourly.idxmax()}:00 (PCU: {weekday_hourly.max():.1f})")
    print(f"Weekend Peak: {weekend_hourly.idxmax()}:00 (PCU: {weekend_hourly.max():.1f})")
    print(f"Weekday Average: {weekday_hourly.mean():.1f}")
    print(f"Weekend Average: {weekend_hourly.mean():.1f}")
    
    # Create comparison plot
    plt.figure(figsize=(15, 8))
    
    plt.plot(weekday_hourly.index, weekday_hourly.values, 
            marker='o', linewidth=3, markersize=8, 
            color='#2E86AB', label='Weekday (Aug 29)', alpha=0.8)
    
    plt.plot(weekend_hourly.index, weekend_hourly.values, 
            marker='s', linewidth=3, markersize=8, 
            color='#A23B72', label='Weekend (Aug 31)', alpha=0.8)
    
    plt.title('24-Hour Traffic Profile: Weekday vs Weekend Comparison', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Hour of Day', fontsize=14, fontweight='bold')
    plt.ylabel('Average PCU (Passenger Car Units)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xticks(range(0, 24), [f'{h:02d}:00' for h in range(24)], rotation=45)
    plt.xlim(-0.5, 23.5)
    plt.legend(loc='upper right')
    
    # Add rush hour backgrounds
    plt.axvspan(6, 10, alpha=0.1, color='orange')
    plt.axvspan(17, 21, alpha=0.1, color='red')
    
    plt.tight_layout()
    
    # Save the comparison graph
    plt.savefig('weekday_vs_weekend_traffic.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.savefig('weekday_vs_weekend_traffic.pdf', bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print("Comparison graph saved as 'weekday_vs_weekend_traffic.png' and 'weekday_vs_weekend_traffic.pdf'")
    
    plt.show()
    
    print("\nAnalysis complete! Check the generated plots above.")
    print("Graphs saved in your project directory:")
    print("- 24_hour_traffic_profile.png (main graph)")
    print("- 24_hour_traffic_profile.pdf (main graph)")
    print("- weekday_vs_weekend_traffic.png (comparison graph)")
    print("- weekday_vs_weekend_traffic.pdf (comparison graph)")

if __name__ == "__main__":
    main()
