"""
SIMPLE 24-Hour Traffic Profiles: Line plots showing PCU patterns by hour
Ready-to-run code for Anaconda - Focused on the specific graph you requested
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set up plotting style
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (15, 8)
plt.rcParams['font.size'] = 12

def load_traffic_data():
    """Load all traffic data from CSV files"""
    print("Loading traffic data...")
    
    data_dir = Path("data")
    all_data = []
    
    # Load all CSV files
    for csv_file in data_dir.glob("*.csv"):
        try:
            print(f"Loading: {csv_file.name}")
            df = pd.read_csv(csv_file)
            
            # Extract hour from Time column (e.g., "8:00-9:00" -> 8)
            df['hour'] = df['Time'].str.extract(r'(\d+):').astype(int)
            
            # Determine if weekend or weekday
            is_weekend = '31' in csv_file.name  # 31st = weekend, 29th = weekday
            
            # Add metadata
            df['filename'] = csv_file.name
            df['is_weekend'] = is_weekend
            df['day_type'] = 'Weekend' if is_weekend else 'Weekday'
            
            # Clean data - remove rows with missing PCU values
            df = df.dropna(subset=['Total Veh. (PCU)', 'hour'])
            df = df[df['Total Veh. (PCU)'] > 0]  # Remove zero PCU values
            
            if not df.empty:
                all_data.append(df)
                
        except Exception as e:
            print(f"Error loading {csv_file.name}: {e}")
            continue
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"Successfully loaded {len(combined_df)} records from {len(all_data)} files")
        return combined_df
    else:
        print("No data loaded successfully!")
        return None

def plot_24_hour_traffic_profiles(data):
    """Generate 24-Hour Traffic Profiles: Line plots showing PCU patterns by hour"""
    
    if data is None:
        print("No data available for plotting")
        return
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    fig.suptitle('24-Hour Traffic Profiles: PCU Patterns by Hour', fontsize=20, fontweight='bold', y=0.98)
    
    # Plot 1: Overall 24-hour profile (all data combined)
    print("Generating overall 24-hour profile...")
    hourly_avg = data.groupby('hour')['Total Veh. (PCU)'].mean()
    
    axes[0, 0].plot(hourly_avg.index, hourly_avg.values, 
                   marker='o', linewidth=3, markersize=8, 
                   color='#2E86AB', label='Average PCU')
    
    # Add peak hour annotation
    peak_hour = hourly_avg.idxmax()
    peak_pcu = hourly_avg.max()
    axes[0, 0].annotate(f'Peak: {peak_hour}:00\nPCU: {peak_pcu:.1f}', 
                       xy=(peak_hour, peak_pcu), 
                       xytext=(peak_hour + 2, peak_pcu + 50),
                       arrowprops=dict(arrowstyle='->', color='red', lw=2),
                       fontsize=10, ha='center',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    axes[0, 0].set_title('Overall 24-Hour Traffic Profile', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Hour of Day')
    axes[0, 0].set_ylabel('Average PCU (Passenger Car Units)')
    axes[0, 0].grid(True, alpha=0.3, linestyle='--')
    axes[0, 0].set_xticks(range(0, 24, 2))
    axes[0, 0].set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 2)], rotation=45)
    axes[0, 0].set_xlim(-0.5, 23.5)
    
    # Add background colors for different time periods
    axes[0, 0].axvspan(6, 10, alpha=0.1, color='orange', label='Morning Rush')
    axes[0, 0].axvspan(17, 21, alpha=0.1, color='red', label='Evening Rush')
    axes[0, 0].legend(loc='upper right')
    
    # Plot 2: Weekday vs Weekend comparison
    print("Generating weekday vs weekend comparison...")
    weekday_data = data[data['is_weekend'] == False]
    weekend_data = data[data['is_weekend'] == True]
    
    weekday_hourly = weekday_data.groupby('hour')['Total Veh. (PCU)'].mean()
    weekend_hourly = weekend_data.groupby('hour')['Total Veh. (PCU)'].mean()
    
    axes[0, 1].plot(weekday_hourly.index, weekday_hourly.values, 
                   marker='o', linewidth=3, markersize=8, 
                   color='#2E86AB', label='Weekday (Aug 29)', alpha=0.8)
    
    axes[0, 1].plot(weekend_hourly.index, weekend_hourly.values, 
                   marker='s', linewidth=3, markersize=8, 
                   color='#A23B72', label='Weekend (Aug 31)', alpha=0.8)
    
    axes[0, 1].set_title('Weekday vs Weekend Comparison', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Hour of Day')
    axes[0, 1].set_ylabel('Average PCU (Passenger Car Units)')
    axes[0, 1].grid(True, alpha=0.3, linestyle='--')
    axes[0, 1].set_xticks(range(0, 24, 2))
    axes[0, 1].set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 2)], rotation=45)
    axes[0, 1].set_xlim(-0.5, 23.5)
    axes[0, 1].legend(loc='upper right')
    
    # Add rush hour backgrounds
    axes[0, 1].axvspan(6, 10, alpha=0.1, color='orange')
    axes[0, 1].axvspan(17, 21, alpha=0.1, color='red')
    
    # Plot 3: Lane type comparison
    print("Generating lane type comparison...")
    lane_hourly = data.groupby(['lane_type', 'hour'])['Total Veh. (PCU)'].mean().unstack(level=0)
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#7209B7']
    lane_types = lane_hourly.columns
    
    for i, lane_type in enumerate(lane_types):
        if lane_type in lane_hourly.columns:
            axes[1, 0].plot(lane_hourly.index, lane_hourly[lane_type], 
                           marker='o', linewidth=3, markersize=6, 
                           color=colors[i % len(colors)], 
                           label=f'{lane_type}', alpha=0.8)
    
    axes[1, 0].set_title('Lane Type Comparison', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Hour of Day')
    axes[1, 0].set_ylabel('Average PCU (Passenger Car Units)')
    axes[1, 0].grid(True, alpha=0.3, linestyle='--')
    axes[1, 0].set_xticks(range(0, 24, 2))
    axes[1, 0].set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 2)], rotation=45)
    axes[1, 0].set_xlim(-0.5, 23.5)
    axes[1, 0].legend(loc='upper right')
    
    # Add rush hour backgrounds
    axes[1, 0].axvspan(6, 10, alpha=0.1, color='orange')
    axes[1, 0].axvspan(17, 21, alpha=0.1, color='red')
    
    # Plot 4: Top 5 routes
    print("Generating top routes analysis...")
    route_avg = data.groupby('route')['Total Veh. (PCU)'].mean().sort_values(ascending=False)
    top_routes = route_avg.head(5)
    
    colors = plt.cm.Set3(range(len(top_routes)))
    
    for i, (route, avg_pcu) in enumerate(top_routes.items()):
        route_data = data[data['route'] == route]
        route_hourly = route_data.groupby('hour')['Total Veh. (PCU)'].mean()
        
        axes[1, 1].plot(route_hourly.index, route_hourly.values, 
                       marker='o', linewidth=2.5, markersize=6, 
                       color=colors[i], label=f'{route[:20]}...' if len(route) > 20 else route, alpha=0.8)
    
    axes[1, 1].set_title('Top 5 Routes by Average Traffic', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Hour of Day')
    axes[1, 1].set_ylabel('Average PCU (Passenger Car Units)')
    axes[1, 1].grid(True, alpha=0.3, linestyle='--')
    axes[1, 1].set_xticks(range(0, 24, 2))
    axes[1, 1].set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 2)], rotation=45)
    axes[1, 1].set_xlim(-0.5, 23.5)
    axes[1, 1].legend(loc='upper right', fontsize=9)
    
    # Add rush hour backgrounds
    axes[1, 1].axvspan(6, 10, alpha=0.1, color='orange')
    axes[1, 1].axvspan(17, 21, alpha=0.1, color='red')
    
    plt.tight_layout()
    plt.show()
    
    # Print statistics
    print("\n" + "="*60)
    print("TRAFFIC STATISTICS SUMMARY")
    print("="*60)
    print(f"Overall Peak Hour: {peak_hour}:00 (PCU: {peak_pcu:.1f})")
    print(f"Overall Average PCU: {hourly_avg.mean():.1f}")
    print(f"Weekday Peak: {weekday_hourly.idxmax()}:00 (PCU: {weekday_hourly.max():.1f})")
    print(f"Weekend Peak: {weekend_hourly.idxmax()}:00 (PCU: {weekend_hourly.max():.1f})")
    print(f"\nTop 5 Routes:")
    for i, (route, avg_pcu) in enumerate(top_routes.items(), 1):
        print(f"{i}. {route}: {avg_pcu:.1f} PCU")
    print("="*60)

def main():
    """Main function to run the analysis"""
    print("="*60)
    print("24-HOUR TRAFFIC PROFILES ANALYSIS")
    print("="*60)
    print("Loading data from 'data' directory...")
    
    # Load data
    data = load_traffic_data()
    
    if data is not None:
        print(f"\nData loaded successfully!")
        print(f"Total records: {len(data)}")
        print(f"Date range: {data['day_type'].value_counts().to_dict()}")
        print(f"Routes: {len(data['route'].unique())}")
        print(f"Lane types: {list(data['lane_type'].unique())}")
        
        # Generate plots
        print(f"\nGenerating 24-Hour Traffic Profiles...")
        plot_24_hour_traffic_profiles(data)
        
        print("\nAnalysis complete! Check the generated plots above.")
    else:
        print("Failed to load data. Please check your 'data' directory.")

if __name__ == "__main__":
    main()
