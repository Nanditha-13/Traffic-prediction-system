"""
24-Hour Traffic Profiles: Line plots showing PCU patterns by hour
Ready-to-run code for Anaconda environment
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set plotting style for better visualization
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 12

class HourlyTrafficProfiles:
    """Generate 24-Hour Traffic Profiles with PCU patterns by hour"""
    
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.raw_data = {}
        self.processed_data = None
        
    def load_all_data(self):
        """Load all raw CSV files and process them"""
        print("Loading all traffic data files...")
        
        csv_files = list(self.data_dir.glob("*.csv"))
        print(f"Found {len(csv_files)} CSV files")
        
        all_data = []
        
        for csv_file in csv_files:
            try:
                print(f"Loading: {csv_file.name}")
                df = pd.read_csv(csv_file)
                
                # Extract route and metadata from filename
                route_info = self.extract_route_info(csv_file.name)
                
                # Extract hour from Time column (e.g., "8:00-9:00" -> 8)
                df['hour'] = df['Time'].str.extract(r'(\d+):').astype(int)
                
                # Add metadata
                df['filename'] = csv_file.name
                df['route'] = route_info['route']
                df['lane_type'] = route_info['lane_type']
                df['date'] = route_info['date']
                df['is_weekend'] = route_info['is_weekend']
                df['day_type'] = 'Weekend' if route_info['is_weekend'] else 'Weekday'
                
                # Clean data - remove rows with missing PCU values
                df = df.dropna(subset=['Total Veh. (PCU)', 'hour'])
                df = df[df['Total Veh. (PCU)'] > 0]  # Remove zero PCU values
                
                if not df.empty:
                    all_data.append(df)
                    self.raw_data[csv_file.name] = df
                    
            except Exception as e:
                print(f"Error loading {csv_file.name}: {e}")
                continue
        
        if all_data:
            self.processed_data = pd.concat(all_data, ignore_index=True)
            print(f"Successfully loaded {len(self.processed_data)} records from {len(all_data)} files")
            print(f"Date range: {self.processed_data['date'].unique()}")
            print(f"Routes: {len(self.processed_data['route'].unique())}")
            print(f"Lane types: {self.processed_data['lane_type'].unique()}")
        else:
            print("No data loaded successfully!")
            return False
        
        return True
    
    def extract_route_info(self, filename):
        """Extract route information from filename"""
        filename_upper = filename.upper()
        
        # Determine lane type
        if 'ML' in filename_upper:
            lane_type = 'ML'
        elif 'SL' in filename_upper:
            if 'RHS' in filename_upper:
                lane_type = 'SL_RHS'
            elif 'LHS' in filename_upper:
                lane_type = 'SL_LHS'
            else:
                lane_type = 'SL'
        else:
            lane_type = 'Entry/Exit'
        
        # Extract date info
        if '29' in filename:
            date = '2013-08-29'
            is_weekend = False
        elif '31' in filename:
            date = '2013-08-31'
            is_weekend = True
        else:
            date = 'Unknown'
            is_weekend = False
        
        # Extract route from filename
        junctions = ['BELLANDUR', 'MARATHAHALLI', 'MARTHAHALLI', 'INTEL', 'SHOBHA', 'DEVARABISAHALLI']
        clean_name = filename_upper.replace('(', '').replace(')', '').replace('_', ' ')
        
        route_parts = []
        for junction in junctions:
            if junction in clean_name:
                route_parts.append(junction.lower())
        
        if len(route_parts) >= 2:
            route = f"{route_parts[0]}_to_{route_parts[1]}"
        elif 'ENTRY' in filename_upper or 'EXIT' in filename_upper:
            if 'DEVARABISAHALLI' in filename_upper:
                route = 'devarabisahalli_entry_exit'
            elif 'SHOBHA' in filename_upper:
                route = 'shobha_entry_exit'
            else:
                route = 'entry_exit'
        else:
            route = "unknown_route"
        
        return {
            'route': route,
            'lane_type': lane_type,
            'date': date,
            'is_weekend': is_weekend
        }
    
    def plot_overall_hourly_profile(self):
        """Plot 1: Overall 24-hour traffic profile (all routes combined)"""
        if self.processed_data is None:
            print("No data loaded. Please run load_all_data() first.")
            return
        
        plt.figure(figsize=(15, 8))
        
        # Calculate average PCU by hour for all data
        hourly_avg = self.processed_data.groupby('hour')['Total Veh. (PCU)'].mean()
        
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
        plt.title('24-Hour Traffic Profile: Average PCU Patterns', fontsize=16, fontweight='bold', pad=20)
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
        plt.show()
        
        # Print statistics
        print(f"\n=== OVERALL TRAFFIC STATISTICS ===")
        print(f"Peak Hour: {peak_hour}:00")
        print(f"Peak PCU: {peak_pcu:.1f}")
        print(f"Average PCU: {hourly_avg.mean():.1f}")
        print(f"Minimum PCU: {hourly_avg.min():.1f} (Hour: {hourly_avg.idxmin()}:00)")
    
    def plot_weekday_vs_weekend(self):
        """Plot 2: Weekday vs Weekend comparison"""
        if self.processed_data is None:
            print("No data loaded. Please run load_all_data() first.")
            return
        
        plt.figure(figsize=(15, 8))
        
        # Separate weekday and weekend data
        weekday_data = self.processed_data[self.processed_data['is_weekend'] == False]
        weekend_data = self.processed_data[self.processed_data['is_weekend'] == True]
        
        # Calculate hourly averages
        weekday_hourly = weekday_data.groupby('hour')['Total Veh. (PCU)'].mean()
        weekend_hourly = weekend_data.groupby('hour')['Total Veh. (PCU)'].mean()
        
        # Plot both lines
        plt.plot(weekday_hourly.index, weekday_hourly.values, 
                marker='o', linewidth=3, markersize=8, 
                color='#2E86AB', label='Weekday (Aug 29)', alpha=0.8)
        
        plt.plot(weekend_hourly.index, weekend_hourly.values, 
                marker='s', linewidth=3, markersize=8, 
                color='#A23B72', label='Weekend (Aug 31)', alpha=0.8)
        
        # Customize the plot
        plt.title('24-Hour Traffic Profile: Weekday vs Weekend Comparison', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Hour of Day', fontsize=14, fontweight='bold')
        plt.ylabel('Average PCU (Passenger Car Units)', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, linestyle='--')
        
        # Set x-axis ticks
        plt.xticks(range(0, 24), [f'{h:02d}:00' for h in range(24)], rotation=45)
        plt.xlim(-0.5, 23.5)
        
        # Add rush hour backgrounds
        plt.axvspan(6, 10, alpha=0.1, color='orange')
        plt.axvspan(17, 21, alpha=0.1, color='red')
        
        plt.legend(loc='upper right', fontsize=12)
        plt.tight_layout()
        plt.show()
        
        # Print comparison statistics
        print(f"\n=== WEEKDAY VS WEEKEND COMPARISON ===")
        print(f"Weekday Peak: {weekday_hourly.idxmax()}:00 (PCU: {weekday_hourly.max():.1f})")
        print(f"Weekend Peak: {weekend_hourly.idxmax()}:00 (PCU: {weekend_hourly.max():.1f})")
        print(f"Weekday Average: {weekday_hourly.mean():.1f}")
        print(f"Weekend Average: {weekend_hourly.mean():.1f}")
    
    def plot_lane_type_comparison(self):
        """Plot 3: Lane type comparison (ML vs SL)"""
        if self.processed_data is None:
            print("No data loaded. Please run load_all_data() first.")
            return
        
        plt.figure(figsize=(15, 8))
        
        # Group by lane type and hour
        lane_hourly = self.processed_data.groupby(['lane_type', 'hour'])['Total Veh. (PCU)'].mean().unstack(level=0)
        
        # Plot each lane type
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#7209B7']
        lane_types = lane_hourly.columns
        
        for i, lane_type in enumerate(lane_types):
            if lane_type in lane_hourly.columns:
                plt.plot(lane_hourly.index, lane_hourly[lane_type], 
                        marker='o', linewidth=3, markersize=6, 
                        color=colors[i % len(colors)], 
                        label=f'{lane_type}', alpha=0.8)
        
        # Customize the plot
        plt.title('24-Hour Traffic Profile: Lane Type Comparison', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Hour of Day', fontsize=14, fontweight='bold')
        plt.ylabel('Average PCU (Passenger Car Units)', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, linestyle='--')
        
        # Set x-axis ticks
        plt.xticks(range(0, 24), [f'{h:02d}:00' for h in range(24)], rotation=45)
        plt.xlim(-0.5, 23.5)
        
        # Add rush hour backgrounds
        plt.axvspan(6, 10, alpha=0.1, color='orange')
        plt.axvspan(17, 21, alpha=0.1, color='red')
        
        plt.legend(loc='upper right', fontsize=12)
        plt.tight_layout()
        plt.show()
        
        # Print lane type statistics
        print(f"\n=== LANE TYPE STATISTICS ===")
        for lane_type in lane_types:
            if lane_type in lane_hourly.columns:
                lane_data = lane_hourly[lane_type].dropna()
                if not lane_data.empty:
                    print(f"{lane_type}: Peak {lane_data.idxmax()}:00 (PCU: {lane_data.max():.1f}), Avg: {lane_data.mean():.1f}")
    
    def plot_top_routes(self, top_n=5):
        """Plot 4: Top N routes by average traffic"""
        if self.processed_data is None:
            print("No data loaded. Please run load_all_data() first.")
            return
        
        plt.figure(figsize=(15, 8))
        
        # Calculate average PCU by route
        route_avg = self.processed_data.groupby('route')['Total Veh. (PCU)'].mean().sort_values(ascending=False)
        top_routes = route_avg.head(top_n)
        
        # Plot each top route
        colors = plt.cm.Set3(np.linspace(0, 1, len(top_routes)))
        
        for i, (route, avg_pcu) in enumerate(top_routes.items()):
            route_data = self.processed_data[self.processed_data['route'] == route]
            route_hourly = route_data.groupby('hour')['Total Veh. (PCU)'].mean()
            
            plt.plot(route_hourly.index, route_hourly.values, 
                    marker='o', linewidth=2.5, markersize=6, 
                    color=colors[i], label=f'{route} (Avg: {avg_pcu:.1f})', alpha=0.8)
        
        # Customize the plot
        plt.title(f'24-Hour Traffic Profile: Top {top_n} Routes by Average Traffic', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Hour of Day', fontsize=14, fontweight='bold')
        plt.ylabel('Average PCU (Passenger Car Units)', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, linestyle='--')
        
        # Set x-axis ticks
        plt.xticks(range(0, 24), [f'{h:02d}:00' for h in range(24)], rotation=45)
        plt.xlim(-0.5, 23.5)
        
        # Add rush hour backgrounds
        plt.axvspan(6, 10, alpha=0.1, color='orange')
        plt.axvspan(17, 21, alpha=0.1, color='red')
        
        plt.legend(loc='upper right', fontsize=10, bbox_to_anchor=(1.0, 1.0))
        plt.tight_layout()
        plt.show()
        
        # Print top routes statistics
        print(f"\n=== TOP {top_n} ROUTES STATISTICS ===")
        for i, (route, avg_pcu) in enumerate(top_routes.items(), 1):
            print(f"{i}. {route}: {avg_pcu:.1f} PCU")
    
    def plot_comprehensive_analysis(self):
        """Plot 5: Comprehensive 4-panel analysis"""
        if self.processed_data is None:
            print("No data loaded. Please run load_all_data() first.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(20, 15))
        fig.suptitle('Comprehensive 24-Hour Traffic Analysis', fontsize=20, fontweight='bold', y=0.98)
        
        # Panel 1: Overall profile
        hourly_avg = self.processed_data.groupby('hour')['Total Veh. (PCU)'].mean()
        axes[0, 0].plot(hourly_avg.index, hourly_avg.values, marker='o', linewidth=3, markersize=6, color='#2E86AB')
        axes[0, 0].set_title('Overall 24-Hour Profile', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Hour of Day')
        axes[0, 0].set_ylabel('Average PCU')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_xticks(range(0, 24, 4))
        axes[0, 0].set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 4)])
        
        # Panel 2: Weekday vs Weekend
        weekday_data = self.processed_data[self.processed_data['is_weekend'] == False]
        weekend_data = self.processed_data[self.processed_data['is_weekend'] == True]
        weekday_hourly = weekday_data.groupby('hour')['Total Veh. (PCU)'].mean()
        weekend_hourly = weekend_data.groupby('hour')['Total Veh. (PCU)'].mean()
        
        axes[0, 1].plot(weekday_hourly.index, weekday_hourly.values, marker='o', linewidth=3, markersize=6, color='#2E86AB', label='Weekday')
        axes[0, 1].plot(weekend_hourly.index, weekend_hourly.values, marker='s', linewidth=3, markersize=6, color='#A23B72', label='Weekend')
        axes[0, 1].set_title('Weekday vs Weekend', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Hour of Day')
        axes[0, 1].set_ylabel('Average PCU')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
        axes[0, 1].set_xticks(range(0, 24, 4))
        axes[0, 1].set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 4)])
        
        # Panel 3: Lane type comparison
        lane_hourly = self.processed_data.groupby(['lane_type', 'hour'])['Total Veh. (PCU)'].mean().unstack(level=0)
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
        for i, lane_type in enumerate(lane_hourly.columns):
            if lane_type in lane_hourly.columns:
                axes[1, 0].plot(lane_hourly.index, lane_hourly[lane_type], 
                               marker='o', linewidth=2, markersize=4, 
                               color=colors[i % len(colors)], label=lane_type)
        axes[1, 0].set_title('Lane Type Comparison', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Hour of Day')
        axes[1, 0].set_ylabel('Average PCU')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()
        axes[1, 0].set_xticks(range(0, 24, 4))
        axes[1, 0].set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 4)])
        
        # Panel 4: Top 5 routes
        route_avg = self.processed_data.groupby('route')['Total Veh. (PCU)'].mean().sort_values(ascending=False)
        top_routes = route_avg.head(5)
        colors = plt.cm.Set3(np.linspace(0, 1, len(top_routes)))
        
        for i, (route, avg_pcu) in enumerate(top_routes.items()):
            route_data = self.processed_data[self.processed_data['route'] == route]
            route_hourly = route_data.groupby('hour')['Total Veh. (PCU)'].mean()
            axes[1, 1].plot(route_hourly.index, route_hourly.values, 
                           marker='o', linewidth=2, markersize=4, 
                           color=colors[i], label=route[:15] + '...' if len(route) > 15 else route)
        
        axes[1, 1].set_title('Top 5 Routes', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Hour of Day')
        axes[1, 1].set_ylabel('Average PCU')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].set_xticks(range(0, 24, 4))
        axes[1, 1].set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 4)])
        
        plt.tight_layout()
        plt.show()
    
    def generate_all_plots(self):
        """Generate all 24-hour traffic profile plots"""
        print("=" * 60)
        print("GENERATING 24-HOUR TRAFFIC PROFILES")
        print("=" * 60)
        
        # Load data
        if not self.load_all_data():
            return
        
        # Generate all plots
        print("\n1. Generating Overall 24-Hour Profile...")
        self.plot_overall_hourly_profile()
        
        print("\n2. Generating Weekday vs Weekend Comparison...")
        self.plot_weekday_vs_weekend()
        
        print("\n3. Generating Lane Type Comparison...")
        self.plot_lane_type_comparison()
        
        print("\n4. Generating Top Routes Analysis...")
        self.plot_top_routes()
        
        print("\n5. Generating Comprehensive Analysis...")
        self.plot_comprehensive_analysis()
        
        print("\n" + "=" * 60)
        print("ALL PLOTS GENERATED SUCCESSFULLY!")
        print("=" * 60)

# Main execution
if __name__ == "__main__":
    print("Starting 24-Hour Traffic Profile Analysis...")
    print("Make sure your data files are in the 'data' directory")
    print("-" * 60)
    
    # Initialize the analyzer
    analyzer = HourlyTrafficProfiles()
    
    # Generate all plots
    analyzer.generate_all_plots()
    
    print("\nAnalysis complete! Check the generated plots above.")
    print("\nTo run individual plots, use:")
    print("analyzer = HourlyTrafficProfiles()")
    print("analyzer.load_all_data()")
    print("analyzer.plot_overall_hourly_profile()  # or any other plot method")
