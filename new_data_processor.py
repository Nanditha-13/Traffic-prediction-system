"""
New Data Processor for Traffic Analysis Project
Handles the new CSV files with ML (Middle Lane) and SL (Service Lane) data
"""

import pandas as pd
import numpy as np
import re
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from config import VEHICLE_TYPES, DATA_DIR

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NewTrafficDataProcessor:
    """Process new CSV files with ML and SL data for traffic prediction"""
    
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.processed_data = {}
        self.junction_mappings = {}
        self.vehicle_pcu_factors = {
            'Two Wheelers': 0.5,
            'Auto Rickshaws': 1.0,
            'Cars/Vans/Jeeps': 1.0,
            'City Bus': 3.0,
            'Long Distance Bus': 3.0,
            'Institutional/Company Bus': 3.0,
            'Mini Bus': 2.0,
            'LCV': 2.0,
            '2 Axle': 2.0,
            '3 Axle': 3.0,
            'Multi Axle': 4.0,
            'Tractor': 1.0,
            'Cycles': 0.2,
            'Bullock Cart': 0.5,
            'Animal Drawn / Others': 0.5
        }
        
    def parse_junction_from_filename(self, filename: str) -> Dict[str, str]:
        """Extract junction information from filename"""
        filename = filename.lower()
        
        # Define junction mappings
        junction_mappings = {
            'bellandur': 'bellandur',
            'martahalli': 'marthahalli', 
            'marthahalli': 'marthahalli',
            'marathahalli': 'marthahalli',
            'devarabisahalli': 'devarabisahalli',
            'devarabisahali': 'devarabisahalli',
            'shobha': 'shobha_iris',
            'intel': 'intel'
        }
        
        # Extract junctions from filename
        junctions = []
        for key, value in junction_mappings.items():
            if key in filename:
                junctions.append(value)
        
        # Determine route direction based on junction order in filename
        if len(junctions) >= 2:
            # Find the order of junctions in the filename
            junction_positions = {}
            for junction in junctions:
                for key, value in junction_mappings.items():
                    if key in filename and value == junction:
                        junction_positions[junction] = filename.find(key)
                        break
            
            # Sort junctions by their position in the filename
            sorted_junctions = sorted(junction_positions.items(), key=lambda x: x[1])
            
            if len(sorted_junctions) >= 2:
                origin = sorted_junctions[0][0]
                destination = sorted_junctions[1][0]
                return {
                    'origin': origin,
                    'destination': destination,
                    'route': f"{origin}_to_{destination}"
                }
            else:
                # Fallback to first two junctions
                return {
                    'origin': junctions[0],
                    'destination': junctions[1],
                    'route': f"{junctions[0]}_to_{junctions[1]}"
                }
        elif len(junctions) == 1:
            # Single junction - try to determine from context
            junction = junctions[0]
            if 'entry' in filename:
                return {
                    'origin': 'external',
                    'destination': junction,
                    'route': f'external_to_{junction}'
                }
            elif 'exit' in filename:
                return {
                    'origin': junction,
                    'destination': 'external',
                    'route': f'{junction}_to_external'
                }
            else:
                return {
                    'origin': junction,
                    'destination': 'unknown',
                    'route': f'{junction}_to_unknown'
                }
        
        return {'origin': 'unknown', 'destination': 'unknown', 'route': 'unknown'}
    
    def parse_time_slot(self, time_str: str) -> Tuple[int, int]:
        """Parse time slot like '8:00-9:00' to start and end hours"""
        try:
            # Handle different time formats
            if '-' in time_str:
                start_time, end_time = time_str.split('-')
                start_hour = int(start_time.split(':')[0])
                end_hour = int(end_time.split(':')[0])
                return start_hour, end_hour
            else:
                # Single time format
                hour = int(time_str.split(':')[0])
                return hour, hour + 1
        except:
            return 0, 1
    
    def process_csv_file(self, file_path: Path) -> Optional[pd.DataFrame]:
        """Process a single CSV file and return structured data"""
        try:
            # Read CSV file with error handling for malformed rows
            df = pd.read_csv(file_path, on_bad_lines='skip')
            
            if df.empty:
                logger.warning(f"Empty file: {file_path}")
                return None
            
            # Parse junction information from filename
            junction_info = self.parse_junction_from_filename(file_path.name)
            
            # Determine lane type and direction
            filename = file_path.name.lower()
            lane_type = 'ML' if 'ml' in filename else 'SL'
            direction = 'LHS' if 'lhs' in filename else 'RHS' if 'rhs' in filename else 'ML'
            
            # Clean column names
            df.columns = df.columns.str.strip()
            
            # Process time column
            if 'Time' in df.columns:
                df['time_slot'] = df['Time']
                df['start_hour'] = df['time_slot'].apply(lambda x: self.parse_time_slot(str(x))[0])
                df['end_hour'] = df['time_slot'].apply(lambda x: self.parse_time_slot(str(x))[1])
                df['hour'] = df['start_hour']  # Use start hour as primary
            else:
                logger.warning(f"No Time column in {file_path}")
                return None
            
            # Calculate total vehicles and PCU
            vehicle_columns = [
                'Two Wheelers', 'Auto Rickshaws', 'Cars/Vans/Jeeps', 'City Bus',
                'Long Distance Bus', 'Institutional/Company Bus', 'Mini Bus', 'LCV',
                '2 Axle', '3 Axle', 'Multi Axle', 'Tractor'
            ]
            
            # Calculate PCU for each vehicle type
            for col in vehicle_columns:
                if col in df.columns:
                    pcu_factor = self.vehicle_pcu_factors.get(col, 1.0)
                    df[f'{col}_pcu'] = df[col] * pcu_factor
            
            # Calculate totals
            available_vehicle_cols = [col for col in vehicle_columns if col in df.columns]
            df['total_vehicles'] = df[available_vehicle_cols].sum(axis=1)
            
            # Use existing PCU column if available, otherwise calculate
            if 'Total Veh. (PCU)' in df.columns:
                df['total_pcu'] = df['Total Veh. (PCU)']
            else:
                pcu_cols = [f'{col}_pcu' for col in available_vehicle_cols]
                df['total_pcu'] = df[pcu_cols].sum(axis=1)
            
            # Add metadata
            df['junction_origin'] = junction_info['origin']
            df['junction_destination'] = junction_info['destination']
            df['route'] = junction_info['route']
            df['lane_type'] = lane_type
            df['direction'] = direction
            df['file_source'] = file_path.name
            
            # Add actual date based on filename
            if '29' in file_path.name:
                # 29-08-2013 (Thursday - Weekday)
                df['date'] = '2013-08-29'
                df['day_of_week'] = 3  # Thursday
                df['is_weekend'] = False
            elif '31' in file_path.name:
                # 31-08-2013 (Saturday - Weekend)
                df['date'] = '2013-08-31'
                df['day_of_week'] = 5  # Saturday
                df['is_weekend'] = True
            else:
                # Fallback to current date
                df['date'] = datetime.now().strftime('%Y-%m-%d')
                df['day_of_week'] = datetime.now().weekday()
                df['is_weekend'] = df['day_of_week'] >= 5
            
            # Calculate flow rate (vehicles per hour)
            df['flow_rate'] = df['total_vehicles'] * 4  # 15-minute intervals
            
            return df
            
        except Exception as e:
            logger.error(f"Error processing {file_path}: {e}")
            return None
    
    def process_all_csv_files(self) -> Dict[str, pd.DataFrame]:
        """Process all CSV files in the data directory"""
        logger.info("Processing all CSV files...")
        
        # Get all CSV files
        csv_files = list(self.data_dir.glob("*.csv"))
        
        # Filter out old processed files
        csv_files = [f for f in csv_files if not f.name.endswith('_processed.csv')]
        
        logger.info(f"Found {len(csv_files)} CSV files to process")
        
        processed_data = {}
        
        for file_path in csv_files:
            logger.info(f"Processing: {file_path.name}")
            df = self.process_csv_file(file_path)
            
            if df is not None and not df.empty:
                # Group by route and lane type
                route = df['route'].iloc[0]
                lane_type = df['lane_type'].iloc[0]
                direction = df['direction'].iloc[0]
                
                key = f"{route}_{lane_type}_{direction}"
                processed_data[key] = df
                
                logger.info(f"Processed {len(df)} records for {key}")
        
        self.processed_data = processed_data
        logger.info(f"Successfully processed {len(processed_data)} datasets")
        
        return processed_data
    
    def create_combined_dataset(self) -> pd.DataFrame:
        """Create a combined dataset from all processed files"""
        if not self.processed_data:
            self.process_all_csv_files()
        
        if not self.processed_data:
            logger.error("No data to combine")
            return pd.DataFrame()
        
        # Combine all datasets
        all_data = []
        for key, df in self.processed_data.items():
            all_data.append(df)
        
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Add route-specific features
        combined_df['route_hour'] = combined_df['route'] + '_' + combined_df['hour'].astype(str)
        
        logger.info(f"Combined dataset created with {len(combined_df)} records")
        
        return combined_df
    
    def get_route_statistics(self) -> Dict[str, Dict]:
        """Get statistics for each route"""
        if not self.processed_data:
            self.process_all_csv_files()
        
        route_stats = {}
        
        for key, df in self.processed_data.items():
            route = df['route'].iloc[0]
            lane_type = df['lane_type'].iloc[0]
            direction = df['direction'].iloc[0]
            
            if route not in route_stats:
                route_stats[route] = {
                    'total_records': 0,
                    'lanes': {},
                    'hourly_stats': {},
                    'peak_hour': 0,
                    'peak_pcu': 0,
                    'max_pcu': 0,
                    'avg_pcu': 0
                }
            
            # Calculate hourly statistics
            hourly_stats = df.groupby('hour')['total_pcu'].agg(['mean', 'max', 'min', 'count']).round(2)
            
            route_stats[route]['lanes'][f"{lane_type}_{direction}"] = {
                'records': len(df),
                'avg_pcu': float(df['total_pcu'].mean()),
                'max_pcu': float(df['total_pcu'].max()),
                'peak_hour': int(hourly_stats['mean'].idxmax()),
                'peak_pcu': float(hourly_stats['mean'].max())
            }
            
            route_stats[route]['total_records'] += len(df)
            
            # Update overall route statistics
            if hourly_stats['mean'].max() > route_stats[route]['peak_pcu']:
                route_stats[route]['peak_hour'] = int(hourly_stats['mean'].idxmax())
                route_stats[route]['peak_pcu'] = float(hourly_stats['mean'].max())
            
            route_stats[route]['max_pcu'] = max(route_stats[route]['max_pcu'], float(df['total_pcu'].max()))
            route_stats[route]['avg_pcu'] = (route_stats[route]['avg_pcu'] + float(df['total_pcu'].mean())) / 2
        
        return route_stats
    
    def save_processed_data(self, output_dir: str = "results"):
        """Save processed data to files"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save individual datasets
        for key, df in self.processed_data.items():
            output_file = output_path / f"{key}_processed.csv"
            df.to_csv(output_file, index=False)
            logger.info(f"Saved {key} to {output_file}")
        
        # Save combined dataset
        combined_df = self.create_combined_dataset()
        if not combined_df.empty:
            combined_file = output_path / "all_junction_data_processed.csv"
            combined_df.to_csv(combined_file, index=False)
            logger.info(f"Saved combined dataset to {combined_file}")
        
        # Save route statistics
        route_stats = self.get_route_statistics()
        stats_file = output_path / "route_statistics.json"
        import json
        
        # Convert numpy types to Python types for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            return obj
        
        route_stats_serializable = convert_numpy_types(route_stats)
        
        with open(stats_file, 'w') as f:
            json.dump(route_stats_serializable, f, indent=2)
        logger.info(f"Saved route statistics to {stats_file}")

if __name__ == "__main__":
    processor = NewTrafficDataProcessor()
    processed_data = processor.process_all_csv_files()
    processor.save_processed_data()
    
    # Print summary
    route_stats = processor.get_route_statistics()
    for route, stats in route_stats.items():
        print(f"\nRoute: {route}")
        print(f"  Total records: {stats['total_records']}")
        print(f"  Peak hour: {stats['peak_hour']}:00")
        print(f"  Peak PCU: {stats['peak_pcu']}")
        print(f"  Max PCU: {stats['max_pcu']}")
        print(f"  Lanes: {list(stats['lanes'].keys())}")
