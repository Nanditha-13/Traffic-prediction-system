"""
New Junction-based traffic prediction system using the new CSV data
Handles ML (Middle Lane) and SL (Service Lane) data for accurate predictions
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os
from pathlib import Path
from typing import List, Dict
import logging
from config import VEHICLE_TYPES
from new_data_processor import NewTrafficDataProcessor

# Set up logging
logger = logging.getLogger(__name__)

class NewJunctionTrafficPredictor:
    """Predict traffic for specific junction pairs using new CSV data"""
    
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.data_processor = NewTrafficDataProcessor(data_dir)
        self.junction_data = {}
        self.junction_patterns = {}
        self.route_patterns = {}
        self.load_junction_data()
    
    def load_junction_data(self):
        """Load all junction-specific data from 2013 CSV files
        
        Data mapping:
        - Files ending with '29.csv' = Weekday data (2013-08-29)
        - Files ending with '31.csv' = Weekend data (2013-08-31)
        - Future dates are mapped to these 2013 patterns
        """
        logger.info("Loading junction data from 2013 CSV survey files...")
        
        # Process all CSV files
        self.data_processor.process_all_csv_files()
        self.junction_data = self.data_processor.processed_data
        
        # Calculate patterns for each route
        self.calculate_route_patterns()
        
        logger.info(f"Loaded data for {len(self.junction_data)} junction datasets from 2013 survey")
    
    def calculate_route_patterns(self):
        """Calculate traffic patterns for each route"""
        for key, df in self.junction_data.items():
            route = df['route'].iloc[0]
            
            if route not in self.route_patterns:
                self.route_patterns[route] = {
                    'hourly_stats': {},
                    'peak_hour': 0,
                    'peak_pcu': 0,
                    'max_pcu': 0,
                    'avg_pcu': 0,
                    'lanes': {},
                    'vehicle_composition': {}
                }
            
            # Calculate hourly statistics
            hourly_stats = df.groupby('hour')['total_pcu'].agg(['mean', 'max', 'min', 'count']).round(2)
            
            # Update route patterns
            for hour, stats in hourly_stats.iterrows():
                if hour not in self.route_patterns[route]['hourly_stats']:
                    self.route_patterns[route]['hourly_stats'][hour] = {
                        'mean_pcu': 0,
                        'max_pcu': 0,
                        'min_pcu': 0,
                        'count': 0
                    }
                
                # Average across lanes
                current = self.route_patterns[route]['hourly_stats'][hour]
                current['mean_pcu'] = (current['mean_pcu'] + stats['mean']) / 2
                current['max_pcu'] = max(current['max_pcu'], stats['max'])
                current['min_pcu'] = min(current['min_pcu'], stats['min'])
                current['count'] += stats['count']
            
            # Update peak information
            if stats['mean'] > self.route_patterns[route]['peak_pcu']:
                self.route_patterns[route]['peak_hour'] = hour
                self.route_patterns[route]['peak_pcu'] = stats['mean']
            
            self.route_patterns[route]['max_pcu'] = max(self.route_patterns[route]['max_pcu'], df['total_pcu'].max())
            self.route_patterns[route]['avg_pcu'] = (self.route_patterns[route]['avg_pcu'] + df['total_pcu'].mean()) / 2
            
            # Store lane information
            lane_type = df['lane_type'].iloc[0]
            direction = df['direction'].iloc[0]
            lane_key = f"{lane_type}_{direction}"
            
            self.route_patterns[route]['lanes'][lane_key] = {
                'avg_pcu': df['total_pcu'].mean(),
                'max_pcu': df['total_pcu'].max(),
                'peak_hour': hourly_stats['mean'].idxmax(),
                'peak_pcu': hourly_stats['mean'].max()
            }
            
            # Calculate vehicle composition
            self.route_patterns[route]['vehicle_composition'] = self.calculate_vehicle_composition(df)
    
    def calculate_vehicle_composition(self, df):
        """Calculate vehicle composition percentages from the data"""
        vehicle_columns = [
            'Two Wheelers', 'Auto Rickshaws', 'Cars/Vans/Jeeps', 'City Bus',
            'Long Distance Bus', 'Institutional/Company Bus', 'Mini Bus', 'LCV',
            '2 Axle', '3 Axle', 'Multi Axle', 'Tractor'
        ]
        
        available_vehicle_cols = [col for col in vehicle_columns if col in df.columns]
        
        if not available_vehicle_cols:
            return {}
        
        # Calculate total vehicles for each type
        vehicle_totals = {}
        for col in available_vehicle_cols:
            vehicle_totals[col] = df[col].sum()
        
        total_vehicles = sum(vehicle_totals.values())
        
        if total_vehicles == 0:
            return {}
        
        # Calculate percentages and PCU
        composition = {}
        for col in available_vehicle_cols:
            count = vehicle_totals[col]
            percentage = (count / total_vehicles) * 100
            
            # Map to standard vehicle types
            vehicle_type = col.lower().replace('/', '_').replace(' ', '_')
            if 'cars' in vehicle_type:
                vehicle_type = 'cars_vans_jeeps'
            elif 'institutional' in vehicle_type:
                vehicle_type = 'institutional_bus'
            elif 'long_distance' in vehicle_type:
                vehicle_type = 'long_distance_bus'
            elif 'mini' in vehicle_type:
                vehicle_type = 'mini_bus'
            elif '2_axle' in vehicle_type:
                vehicle_type = '2_axle'
            elif '3_axle' in vehicle_type:
                vehicle_type = '3_axle'
            elif 'multi_axle' in vehicle_type:
                vehicle_type = 'multi_axle'
            elif 'two_wheelers' in vehicle_type:
                vehicle_type = 'two_wheelers'
            elif 'auto_rickshaws' in vehicle_type:
                vehicle_type = 'auto_rickshaws'
            elif 'city_bus' in vehicle_type:
                vehicle_type = 'city_bus'
            elif 'tractor' in vehicle_type:
                vehicle_type = 'tractor'
            
            pcu_factor = VEHICLE_TYPES.get(vehicle_type, {}).get('pcu', 1.0)
            pcu = count * pcu_factor
            
            composition[vehicle_type] = {
                'percentage': round(percentage, 1),
                'count': int(count),
                'pcu': round(pcu, 1)
            }
        
        return composition
    
    def predict_traffic(self, origin: str, destination: str, hour: int, is_weekend: bool = False, lane_type: str = None):
        """Predict traffic for a specific route and time with optional lane filtering
        
        Maps future dates to 2013 data:
        - Weekday -> use 2013-08-29 CSVs
        - Weekend -> use 2013-08-31 CSVs
        """
        # Map dashboard junction names to internal CSV keys
        route_mapping = {
            'sarjapur_road': 'bellandur',
            'sarjapur_road_junction': 'bellandur',
            'shobha_iris': 'shobha_iris',
            'sobha_iris': 'shobha_iris',
            'marthahalli': 'marthahalli',  # Standardized to single 'h' spelling
            'marathahalli': 'marthahalli',  # Map double 'h' to single 'h'
            'marathalli': 'marthahalli',    # Handle variation
            'bellandur': 'bellandur',
            'intel': 'intel',
            'intel_campus': 'intel',
            'devarabisahalli': 'devarabisahalli',
            'devarabissana_halli': 'devarabisahalli',
            'external': 'external'
        }
        
        # Map origin and destination to CSV data names
        mapped_origin = route_mapping.get(origin, origin)
        mapped_destination = route_mapping.get(destination, destination)
        
        route_key = f"{mapped_origin}_to_{mapped_destination}"
        
        # Try different route variations
        possible_routes = [
            route_key,
            f"{mapped_origin}_to_{mapped_destination.replace('_', '')}",
            f"{mapped_origin.replace('_', '')}_to_{mapped_destination}",
            f"{mapped_origin.replace('_', '')}_to_{mapped_destination.replace('_', '')}"
        ]
        
        route_data = None
        for route in possible_routes:
            if route in self.route_patterns:
                route_data = self.route_patterns[route]
                break
        
        if not route_data:
            print(f"WARNING: No CSV data found for route {origin} to {destination} (mapped to {route_key})")
            return {
                'traffic_volume': 0,
                'traffic_level': 'No Data',
                'color': 'gray',
                'total_vehicles': 0,
                'route': f"{origin} to {destination}",
                'hour': hour,
                'is_weekend': is_weekend,
                'vehicle_composition': {},
                'max_pcu': 0,
                'avg_pcu': 0,
                'data_source': 'No CSV data available'
            }
        
        # If lane_type is specified, filter data by lane
        if lane_type:
            return self.predict_lane_specific_traffic(origin, destination, hour, is_weekend, lane_type)
        
        # Get hourly statistics
        hourly_stats = route_data['hourly_stats']
        
        # Find the best matching hour
        if hour in hourly_stats:
            hour_data = hourly_stats[hour]
        else:
            # Find closest hour
            available_hours = list(hourly_stats.keys())
            closest_hour = min(available_hours, key=lambda x: abs(x - hour))
            hour_data = hourly_stats[closest_hour]
        
        # Calculate traffic volume based on hour data
        base_pcu = hour_data['mean_pcu']
        
        # Apply weekend adjustment
        if is_weekend:
            base_pcu *= 0.8  # Weekend traffic is typically lower
        
        # Calculate total vehicles based on PCU
        total_vehicles = int(base_pcu * 1.2)  # Rough conversion from PCU to vehicle count
        
        # Determine traffic level based on actual data ranges
        max_pcu = route_data.get('max_pcu', 1000)
        # Use percentile-based thresholds
        if base_pcu < max_pcu * 0.25:
            traffic_level = "Low"
            color = "green"
        elif base_pcu < max_pcu * 0.5:
            traffic_level = "Medium"
            color = "yellow"
        elif base_pcu < max_pcu * 0.75:
            traffic_level = "High"
            color = "orange"
        else:
            traffic_level = "Severe"
            color = "red"
        
        # Get vehicle composition - use a sample of the actual data
        vehicle_composition = {}
        if 'vehicle_composition' in route_data:
            vehicle_composition = route_data['vehicle_composition']
        
        return {
            'traffic_volume': round(base_pcu, 1),
            'traffic_level': traffic_level,
            'color': color,
            'total_vehicles': total_vehicles,
            'route': f"{origin} to {destination}",
            'hour': hour,
            'is_weekend': is_weekend,
            'vehicle_composition': vehicle_composition,
            'max_pcu': route_data['max_pcu'],
            'avg_pcu': route_data['avg_pcu']
        }
    
    def predict_lane_specific_traffic(self, origin: str, destination: str, hour: int, is_weekend: bool, lane_type: str):
        """Predict traffic for specific lane types (ML, SL, LHS, RHS)"""
        # Map old route names to new CSV data routes
        route_mapping = {
            'sarjapur_road': 'bellandur',
            'sarjapur_road_junction': 'bellandur',
            'shobha_iris': 'shobha_iris',
            'sobha_iris': 'shobha_iris',
            'marthahalli': 'marthahalli',  # Standardized to single 'h' spelling
            'marathahalli': 'marthahalli',  # Map double 'h' to single 'h'
            'marathalli': 'marthahalli',  # Handle variation
            'bellandur': 'bellandur',
            'intel': 'intel',
            'intel_campus': 'intel',
            'devarabisahalli': 'devarabisahalli',
            'devarabissana_halli': 'devarabisahalli',
            'external': 'external'
        }
        
        mapped_origin = route_mapping.get(origin, origin)
        mapped_destination = route_mapping.get(destination, destination)
        
        # Find lane-specific data
        lane_data = None
        lane_key = None
        
        # Search for specific lane combinations
        possible_lane_keys = [
            f"{mapped_origin}_to_{mapped_destination}_{lane_type}_{lane_type}",
            f"{mapped_origin}_to_{mapped_destination}_{lane_type}_ML",
            f"{mapped_origin}_to_{mapped_destination}_{lane_type}_SL",
            f"{mapped_origin}_to_{mapped_destination}_ML_{lane_type}",
            f"{mapped_origin}_to_{mapped_destination}_SL_{lane_type}"
        ]
        
        for key in possible_lane_keys:
            if key in self.junction_data:
                lane_data = self.junction_data[key]
                lane_key = key
                break
        
        if lane_data is None or lane_data.empty:
            # Fallback to general route data
            return self.predict_traffic(origin, destination, hour, is_weekend)
        
        # Calculate lane-specific statistics
        lane_stats = self.calculate_lane_statistics(lane_data)
        
        # Get hourly data for the lane
        hourly_stats = lane_stats['hourly_stats']
        
        # Find the best matching hour
        if hour in hourly_stats:
            hour_data = hourly_stats[hour]
        else:
            available_hours = list(hourly_stats.keys())
            closest_hour = min(available_hours, key=lambda x: abs(x - hour))
            hour_data = hourly_stats[closest_hour]
        
        # Calculate traffic volume
        base_pcu = hour_data['mean_pcu']
        
        # Apply weekend adjustment
        if is_weekend:
            base_pcu *= 0.8
        
        # Calculate total vehicles
        total_vehicles = int(base_pcu * 1.2)
        
        # Determine traffic level based on actual data ranges
        max_pcu = lane_stats.get('max_pcu', 1000)
        # Use percentile-based thresholds
        if base_pcu < max_pcu * 0.25:
            traffic_level = "Low"
            color = "green"
        elif base_pcu < max_pcu * 0.5:
            traffic_level = "Medium"
            color = "yellow"
        elif base_pcu < max_pcu * 0.75:
            traffic_level = "High"
            color = "orange"
        else:
            traffic_level = "Severe"
            color = "red"
        
        # Get vehicle composition for this lane
        vehicle_composition = self.calculate_vehicle_composition_for_lane(lane_data)
        
        return {
            'traffic_volume': round(base_pcu, 1),
            'traffic_level': traffic_level,
            'color': color,
            'total_vehicles': total_vehicles,
            'route': f"{origin} to {destination}",
            'hour': hour,
            'is_weekend': is_weekend,
            'lane_type': lane_type,
            'lane_key': lane_key,
            'vehicle_composition': vehicle_composition,
            'max_pcu': lane_stats['max_pcu'],
            'avg_pcu': lane_stats['avg_pcu'],
            'lane_specific': True
        }
    
    def calculate_lane_statistics(self, lane_data):
        """Calculate statistics for a specific lane dataset"""
        if lane_data.empty:
            return {'hourly_stats': {}, 'max_pcu': 0, 'avg_pcu': 0}
        
        # Group by hour
        hourly_stats = {}
        for hour in range(24):
            hour_data = lane_data[lane_data['hour'] == hour]
            if not hour_data.empty:
                hourly_stats[hour] = {
                    'mean_pcu': hour_data['Total Veh. (PCU)'].mean(),
                    'max_pcu': hour_data['Total Veh. (PCU)'].max(),
                    'min_pcu': hour_data['Total Veh. (PCU)'].min(),
                    'count': len(hour_data)
                }
        
        return {
            'hourly_stats': hourly_stats,
            'max_pcu': lane_data['Total Veh. (PCU)'].max(),
            'avg_pcu': lane_data['Total Veh. (PCU)'].mean()
        }
    
    def calculate_vehicle_composition_for_lane(self, lane_data):
        """Calculate vehicle composition for a specific lane"""
        if lane_data.empty:
            return {}
        
        vehicle_columns = [
            'Two Wheelers', 'Auto Rickshaws', 'Cars/Vans/Jeeps', 'City Bus',
            'Long Distance Bus', 'Institutional/Company Bus', 'Mini Bus', 'LCV',
            '2 Axle', '3 Axle', 'Multi Axle', 'Tractor'
        ]
        
        available_vehicle_cols = [col for col in vehicle_columns if col in lane_data.columns]
        
        if not available_vehicle_cols:
            return {}
        
        # Calculate total vehicles for each type
        vehicle_totals = {}
        for col in available_vehicle_cols:
            vehicle_totals[col] = lane_data[col].sum()
        
        total_vehicles = sum(vehicle_totals.values())
        
        if total_vehicles == 0:
            return {}
        
        # Calculate percentages and PCU
        composition = {}
        for col in available_vehicle_cols:
            count = vehicle_totals[col]
            percentage = (count / total_vehicles) * 100
            
            # Map to standard vehicle types
            vehicle_type = col.lower().replace('/', '_').replace(' ', '_')
            if 'cars' in vehicle_type:
                vehicle_type = 'cars_vans_jeeps'
            elif 'institutional' in vehicle_type:
                vehicle_type = 'institutional_bus'
            elif 'long_distance' in vehicle_type:
                vehicle_type = 'long_distance_bus'
            elif 'mini' in vehicle_type:
                vehicle_type = 'mini_bus'
            elif '2_axle' in vehicle_type:
                vehicle_type = '2_axle'
            elif '3_axle' in vehicle_type:
                vehicle_type = '3_axle'
            elif 'multi_axle' in vehicle_type:
                vehicle_type = 'multi_axle'
            elif 'two_wheelers' in vehicle_type:
                vehicle_type = 'two_wheelers'
            elif 'auto_rickshaws' in vehicle_type:
                vehicle_type = 'auto_rickshaws'
            elif 'city_bus' in vehicle_type:
                vehicle_type = 'city_bus'
            elif 'tractor' in vehicle_type:
                vehicle_type = 'tractor'
            elif 'lcv' in vehicle_type:
                vehicle_type = 'lcv'
            
            # Calculate PCU for this vehicle type
            pcu = count * VEHICLE_TYPES.get(vehicle_type, 1.0)
            
            composition[vehicle_type] = {
                'count': int(count),
                'percentage': round(percentage, 1),
                'pcu': round(pcu, 1)
            }
        
        return composition
    