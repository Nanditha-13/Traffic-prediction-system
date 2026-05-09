"""
Comprehensive Graph Plotting Examples for Conference Paper
Demonstrates how to load and visualize all available datasets
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class TrafficDataVisualizer:
    """Comprehensive traffic data visualization class"""
    
    def __init__(self, data_dir="data", results_dir="results"):
        self.data_dir = Path(data_dir)
        self.results_dir = Path(results_dir)
        self.raw_data = {}
        self.processed_data = {}
        self.route_stats = {}
        
    def load_all_data(self):
        """Load all available datasets"""
        print("Loading all datasets...")
        
        # Load raw CSV files
        self.load_raw_data()
        
        # Load processed data
        self.load_processed_data()
        
        # Load route statistics
        self.load_route_statistics()
        
        print(f"Loaded {len(self.raw_data)} raw files, {len(self.processed_data)} processed files")
    
    def load_raw_data(self):
        """Load all raw CSV files"""
        csv_files = list(self.data_dir.glob("*.csv"))
        
        for file_path in csv_files:
            try:
                df = pd.read_csv(file_path)
                # Extract route info from filename
                route_info = self.extract_route_info(file_path.name)
                df['route'] = route_info['route']
                df['lane_type'] = route_info['lane_type']
                df['date'] = route_info['date']
                df['is_weekend'] = route_info['is_weekend']
                
                # Extract hour from time
                df['hour'] = df['Time'].str.extract(r'(\d+):').astype(int)
                
                self.raw_data[file_path.name] = df
            except Exception as e:
                print(f"Error loading {file_path.name}: {e}")
    
    def load_processed_data(self):
        """Load processed data files"""
        processed_files = list(self.results_dir.glob("*_processed.csv"))
        
        for file_path in processed_files:
            try:
                df = pd.read_csv(file_path)
                self.processed_data[file_path.name] = df
            except Exception as e:
                print(f"Error loading {file_path.name}: {e}")
    
    def load_route_statistics(self):
        """Load route statistics JSON"""
        try:
            with open(self.results_dir / "route_statistics.json", 'r') as f:
                self.route_stats = json.load(f)
        except Exception as e:
            print(f"Error loading route statistics: {e}")
    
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
            lane_type = 'Unknown'
        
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
        
        # Extract route
        junctions = ['BELLANDUR', 'MARATHAHALLI', 'MARTHAHALLI', 'INTEL', 'SHOBHA', 'DEVARABISAHALLI']
        clean_name = filename_upper.replace('(', '').replace(')', '').replace('_', ' ')
        
        route_parts = []
        for junction in junctions:
            if junction in clean_name:
                route_parts.append(junction.lower())
        
        if len(route_parts) >= 2:
            route = f"{route_parts[0]}_to_{route_parts[1]}"
        else:
            route = "unknown_route"
        
        return {
            'route': route,
            'lane_type': lane_type,
            'date': date,
            'is_weekend': is_weekend
        }
    
    def plot_hourly_traffic_patterns(self):
        """Plot 1: Hourly traffic patterns for different routes"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Hourly Traffic Patterns by Route and Lane Type', fontsize=16)
        
        # Combine all raw data
        all_data = []
        for filename, df in self.raw_data.items():
            if 'hour' in df.columns and 'Total Veh. (PCU)' in df.columns:
                df_clean = df[df['hour'].notna()].copy()
                df_clean['filename'] = filename
                all_data.append(df_clean)
        
        if not all_data:
            print("No data available for hourly patterns")
            return
        
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Plot 1: All routes combined
        hourly_avg = combined_df.groupby('hour')['Total Veh. (PCU)'].mean()
        axes[0, 0].plot(hourly_avg.index, hourly_avg.values, marker='o', linewidth=2)
        axes[0, 0].set_title('Average Hourly Traffic (All Routes)')
        axes[0, 0].set_xlabel('Hour of Day')
        axes[0, 0].set_ylabel('Average PCU')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Weekday vs Weekend
        weekday_data = combined_df[combined_df['is_weekend'] == False]
        weekend_data = combined_df[combined_df['is_weekend'] == True]
        
        if not weekday_data.empty:
            weekday_avg = weekday_data.groupby('hour')['Total Veh. (PCU)'].mean()
            axes[0, 1].plot(weekday_avg.index, weekday_avg.values, marker='o', label='Weekday', linewidth=2)
        
        if not weekend_data.empty:
            weekend_avg = weekend_data.groupby('hour')['Total Veh. (PCU)'].mean()
            axes[0, 1].plot(weekend_avg.index, weekend_avg.values, marker='s', label='Weekend', linewidth=2)
        
        axes[0, 1].set_title('Weekday vs Weekend Traffic Patterns')
        axes[0, 1].set_xlabel('Hour of Day')
        axes[0, 1].set_ylabel('Average PCU')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Lane type comparison
        lane_comparison = combined_df.groupby(['hour', 'lane_type'])['Total Veh. (PCU)'].mean().unstack()
        if not lane_comparison.empty:
            for lane in lane_comparison.columns:
                axes[1, 0].plot(lane_comparison.index, lane_comparison[lane], marker='o', label=lane, linewidth=2)
            axes[1, 0].set_title('Traffic by Lane Type')
            axes[1, 0].set_xlabel('Hour of Day')
            axes[1, 0].set_ylabel('Average PCU')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Top routes
        route_avg = combined_df.groupby('route')['Total Veh. (PCU)'].mean().sort_values(ascending=False).head(5)
        axes[1, 1].bar(range(len(route_avg)), route_avg.values)
        axes[1, 1].set_title('Top 5 Routes by Average Traffic')
        axes[1, 1].set_xlabel('Route')
        axes[1, 1].set_ylabel('Average PCU')
        axes[1, 1].set_xticks(range(len(route_avg)))
        axes[1, 1].set_xticklabels(route_avg.index, rotation=45, ha='right')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_vehicle_composition(self):
        """Plot 2: Vehicle composition analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Vehicle Composition Analysis', fontsize=16)
        
        # Combine all raw data
        all_data = []
        for filename, df in self.raw_data.items():
            if 'Total Veh. (PCU)' in df.columns:
                df_clean = df.copy()
                df_clean['filename'] = filename
                all_data.append(df_clean)
        
        if not all_data:
            print("No data available for vehicle composition")
            return
        
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Vehicle type columns
        vehicle_cols = ['Two Wheelers', 'Auto Rickshaws', 'Cars/Vans/Jeeps', 'City Bus', 
                       'Long Distance Bus', 'Institutional/Company Bus', 'Mini Bus', 'LCV',
                       '2 Axle', '3 Axle', 'Multi Axle', 'Tractor']
        
        # Plot 1: Vehicle type distribution (pie chart)
        vehicle_totals = combined_df[vehicle_cols].sum()
        vehicle_totals = vehicle_totals[vehicle_totals > 0]  # Remove zero values
        
        axes[0, 0].pie(vehicle_totals.values, labels=vehicle_totals.index, autopct='%1.1f%%', startangle=90)
        axes[0, 0].set_title('Vehicle Type Distribution (Count)')
        
        # Plot 2: PCU contribution by vehicle type
        pcu_cols = [col + '_pcu' for col in vehicle_cols if col + '_pcu' in combined_df.columns]
        if pcu_cols:
            pcu_totals = combined_df[pcu_cols].sum()
            pcu_totals = pcu_totals[pcu_totals > 0]
            
            axes[0, 1].bar(range(len(pcu_totals)), pcu_totals.values)
            axes[0, 1].set_title('PCU Contribution by Vehicle Type')
            axes[0, 1].set_xlabel('Vehicle Type')
            axes[0, 1].set_ylabel('Total PCU')
            axes[0, 1].set_xticks(range(len(pcu_totals)))
            axes[0, 1].set_xticklabels(pcu_totals.index, rotation=45, ha='right')
        
        # Plot 3: Vehicle composition by time of day
        if 'hour' in combined_df.columns:
            hourly_vehicles = combined_df.groupby('hour')[vehicle_cols].mean()
            hourly_vehicles = hourly_vehicles[vehicle_cols].fillna(0)
            
            # Plot top 5 vehicle types
            top_vehicles = vehicle_totals.nlargest(5).index
            for vehicle in top_vehicles:
                if vehicle in hourly_vehicles.columns:
                    axes[1, 0].plot(hourly_vehicles.index, hourly_vehicles[vehicle], marker='o', label=vehicle, linewidth=2)
            
            axes[1, 0].set_title('Vehicle Composition by Hour (Top 5 Types)')
            axes[1, 0].set_xlabel('Hour of Day')
            axes[1, 0].set_ylabel('Average Count')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: PCU vs Vehicle Count scatter
        if 'Total Veh. (No.)' in combined_df.columns and 'Total Veh. (PCU)' in combined_df.columns:
            sample_data = combined_df.sample(min(1000, len(combined_df)))  # Sample for performance
            axes[1, 1].scatter(sample_data['Total Veh. (No.)'], sample_data['Total Veh. (PCU)'], alpha=0.6)
            axes[1, 1].set_title('PCU vs Vehicle Count')
            axes[1, 1].set_xlabel('Total Vehicles (Count)')
            axes[1, 1].set_ylabel('Total PCU')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_route_comparison(self):
        """Plot 3: Route comparison analysis"""
        if not self.route_stats:
            print("No route statistics available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Route Comparison Analysis', fontsize=16)
        
        # Extract route data
        routes = list(self.route_stats.keys())
        avg_pcu = [self.route_stats[route]['avg_pcu'] for route in routes]
        max_pcu = [self.route_stats[route]['max_pcu'] for route in routes]
        total_records = [self.route_stats[route]['total_records'] for route in routes]
        
        # Plot 1: Average PCU by route
        axes[0, 0].bar(range(len(routes)), avg_pcu)
        axes[0, 0].set_title('Average PCU by Route')
        axes[0, 0].set_xlabel('Route')
        axes[0, 0].set_ylabel('Average PCU')
        axes[0, 0].set_xticks(range(len(routes)))
        axes[0, 0].set_xticklabels(routes, rotation=45, ha='right')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Max PCU by route
        axes[0, 1].bar(range(len(routes)), max_pcu, color='orange')
        axes[0, 1].set_title('Maximum PCU by Route')
        axes[0, 1].set_xlabel('Route')
        axes[0, 1].set_ylabel('Maximum PCU')
        axes[0, 1].set_xticks(range(len(routes)))
        axes[0, 1].set_xticklabels(routes, rotation=45, ha='right')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Data availability by route
        axes[1, 0].bar(range(len(routes)), total_records, color='green')
        axes[1, 0].set_title('Data Availability by Route')
        axes[1, 0].set_xlabel('Route')
        axes[1, 0].set_ylabel('Number of Records')
        axes[1, 0].set_xticks(range(len(routes)))
        axes[1, 0].set_xticklabels(routes, rotation=45, ha='right')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Lane type performance
        lane_data = {}
        for route, data in self.route_stats.items():
            if 'lanes' in data:
                for lane, lane_data in data['lanes'].items():
                    if lane not in lane_data:
                        lane_data[lane] = []
                    lane_data[lane].append(lane_data['avg_pcu'])
        
        # Create box plot for lane types
        lane_types = list(lane_data.keys())
        lane_values = [lane_data[lane] for lane in lane_types]
        
        axes[1, 1].boxplot(lane_values, labels=lane_types)
        axes[1, 1].set_title('PCU Distribution by Lane Type')
        axes[1, 1].set_xlabel('Lane Type')
        axes[1, 1].set_ylabel('Average PCU')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_aqi_analysis(self):
        """Plot 4: AQI impact analysis"""
        # AQI impact factors
        aqi_factors = {
            'Cars/Vans/Jeeps': 0.0035,
            'Two Wheelers': 0.00093,
            'Auto Rickshaws': 0.0046,
            'LCV': 0.0116,
            'Mini Bus': 0.0139,
            '2 Axle': 0.0231,
            '3 Axle': 0.0347,
            'Multi Axle': 0.0347,
            'Tractor': 0.0347
        }
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('AQI Impact Analysis', fontsize=16)
        
        # Combine all raw data
        all_data = []
        for filename, df in self.raw_data.items():
            if 'Total Veh. (PCU)' in df.columns:
                df_clean = df.copy()
                df_clean['filename'] = filename
                all_data.append(df_clean)
        
        if not all_data:
            print("No data available for AQI analysis")
            return
        
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Calculate AQI impact for each record
        aqi_impact = []
        for _, row in combined_df.iterrows():
            total_impact = 0
            for vehicle_type, factor in aqi_factors.items():
                if vehicle_type in row and pd.notna(row[vehicle_type]):
                    total_impact += row[vehicle_type] * factor * 10  # Assume 10km distance
            aqi_impact.append(total_impact)
        
        combined_df['aqi_impact'] = aqi_impact
        
        # Plot 1: AQI impact by hour
        if 'hour' in combined_df.columns:
            hourly_aqi = combined_df.groupby('hour')['aqi_impact'].mean()
            axes[0, 0].plot(hourly_aqi.index, hourly_aqi.values, marker='o', linewidth=2, color='red')
            axes[0, 0].set_title('AQI Impact by Hour of Day')
            axes[0, 0].set_xlabel('Hour of Day')
            axes[0, 0].set_ylabel('Average AQI Impact')
            axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: AQI impact vs PCU
        sample_data = combined_df.sample(min(1000, len(combined_df)))
        axes[0, 1].scatter(sample_data['Total Veh. (PCU)'], sample_data['aqi_impact'], alpha=0.6, color='red')
        axes[0, 1].set_title('AQI Impact vs Traffic Volume (PCU)')
        axes[0, 1].set_xlabel('Total PCU')
        axes[0, 1].set_ylabel('AQI Impact')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Vehicle type AQI contribution
        vehicle_aqi_contribution = {}
        for vehicle_type, factor in aqi_factors.items():
            if vehicle_type in combined_df.columns:
                total_vehicles = combined_df[vehicle_type].sum()
                vehicle_aqi_contribution[vehicle_type] = total_vehicles * factor * 10
        
        if vehicle_aqi_contribution:
            vehicles = list(vehicle_aqi_contribution.keys())
            contributions = list(vehicle_aqi_contribution.values())
            
            axes[1, 0].bar(range(len(vehicles)), contributions, color='orange')
            axes[1, 0].set_title('AQI Contribution by Vehicle Type')
            axes[1, 0].set_xlabel('Vehicle Type')
            axes[1, 0].set_ylabel('Total AQI Impact')
            axes[1, 0].set_xticks(range(len(vehicles)))
            axes[1, 0].set_xticklabels(vehicles, rotation=45, ha='right')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Route AQI comparison
        if 'route' in combined_df.columns:
            route_aqi = combined_df.groupby('route')['aqi_impact'].mean().sort_values(ascending=False)
            axes[1, 1].bar(range(len(route_aqi)), route_aqi.values, color='purple')
            axes[1, 1].set_title('Average AQI Impact by Route')
            axes[1, 1].set_xlabel('Route')
            axes[1, 1].set_ylabel('Average AQI Impact')
            axes[1, 1].set_xticks(range(len(route_aqi)))
            axes[1, 1].set_xticklabels(route_aqi.index, rotation=45, ha='right')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def create_interactive_dashboard(self):
        """Create an interactive Plotly dashboard"""
        # Combine all data for interactive visualization
        all_data = []
        for filename, df in self.raw_data.items():
            if 'Total Veh. (PCU)' in df.columns and 'hour' in df.columns:
                df_clean = df[df['hour'].notna()].copy()
                df_clean['filename'] = filename
                all_data.append(df_clean)
        
        if not all_data:
            print("No data available for interactive dashboard")
            return
        
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Hourly Traffic Patterns', 'Vehicle Composition', 
                          'Route Comparison', 'AQI Impact Analysis'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Plot 1: Hourly patterns
        hourly_avg = combined_df.groupby('hour')['Total Veh. (PCU)'].mean()
        fig.add_trace(
            go.Scatter(x=hourly_avg.index, y=hourly_avg.values, mode='lines+markers', name='Average PCU'),
            row=1, col=1
        )
        
        # Plot 2: Vehicle composition
        vehicle_cols = ['Two Wheelers', 'Auto Rickshaws', 'Cars/Vans/Jeeps', 'City Bus', 'Mini Bus', 'LCV']
        vehicle_totals = combined_df[vehicle_cols].sum()
        vehicle_totals = vehicle_totals[vehicle_totals > 0]
        
        fig.add_trace(
            go.Bar(x=vehicle_totals.index, y=vehicle_totals.values, name='Vehicle Count'),
            row=1, col=2
        )
        
        # Plot 3: Route comparison
        if self.route_stats:
            routes = list(self.route_stats.keys())
            avg_pcu = [self.route_stats[route]['avg_pcu'] for route in routes]
            fig.add_trace(
                go.Bar(x=routes, y=avg_pcu, name='Average PCU'),
                row=2, col=1
            )
        
        # Plot 4: AQI impact
        aqi_factors = {'Cars/Vans/Jeeps': 0.0035, 'Two Wheelers': 0.00093, 'Auto Rickshaws': 0.0046}
        aqi_impact = []
        for _, row in combined_df.iterrows():
            total_impact = 0
            for vehicle_type, factor in aqi_factors.items():
                if vehicle_type in row and pd.notna(row[vehicle_type]):
                    total_impact += row[vehicle_type] * factor * 10
            aqi_impact.append(total_impact)
        
        combined_df['aqi_impact'] = aqi_impact
        hourly_aqi = combined_df.groupby('hour')['aqi_impact'].mean()
        
        fig.add_trace(
            go.Scatter(x=hourly_aqi.index, y=hourly_aqi.values, mode='lines+markers', name='AQI Impact'),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title_text="Traffic Analysis Interactive Dashboard",
            showlegend=True,
            height=800
        )
        
        fig.show()
    
    def generate_all_graphs(self):
        """Generate all recommended graphs for conference paper"""
        print("Generating comprehensive graph suite for conference paper...")
        
        # Load all data
        self.load_all_data()
        
        # Generate all graph types
        print("\n1. Generating hourly traffic patterns...")
        self.plot_hourly_traffic_patterns()
        
        print("\n2. Generating vehicle composition analysis...")
        self.plot_vehicle_composition()
        
        print("\n3. Generating route comparison analysis...")
        self.plot_route_comparison()
        
        print("\n4. Generating AQI impact analysis...")
        self.plot_aqi_analysis()
        
        print("\n5. Creating interactive dashboard...")
        self.create_interactive_dashboard()
        
        print("\nAll graphs generated successfully!")

# Example usage
if __name__ == "__main__":
    # Initialize visualizer
    visualizer = TrafficDataVisualizer()
    
    # Generate all graphs
    visualizer.generate_all_graphs()
    
    # You can also generate individual graphs:
    # visualizer.load_all_data()
    # visualizer.plot_hourly_traffic_patterns()
    # visualizer.plot_vehicle_composition()
    # visualizer.plot_route_comparison()
    # visualizer.plot_aqi_analysis()
    # visualizer.create_interactive_dashboard()
