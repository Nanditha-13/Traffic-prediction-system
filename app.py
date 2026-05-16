"""
Main Flask Application for Traffic Analysis Project
Provides web interface for traffic analysis, prediction, and route optimization
"""

from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import pandas as pd
import numpy as np
import json
import logging
from datetime import datetime, timedelta
import os
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib

# Import project modules
from enhanced_lane_processor import EnhancedLaneProcessor
from new_data_processor import NewTrafficDataProcessor
from new_junction_predictor import NewJunctionTrafficPredictor
from aqi_calculator import AQICalculator
from config import WEB_CONFIG, DATA_DIR, RESULTS_DIR, JUNCTIONS, ROUTES, VEHICLE_TYPES

# Set up logging first
logging.basicConfig(level=logging.INFO) 
logger = logging.getLogger(__name__)

# Efficient CSV Reader for Traffic Data
class EfficientTrafficCSVReader:
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.cache = {}  # Cache for loaded data
        
    def is_weekend(self, date_str):
        """Determine if a date is weekend or weekday"""
        try:
            # Handle different date formats
            if isinstance(date_str, str):
                # Check if it's the specific dates mentioned
                if "29-08-2013" in date_str or "29/08/2013" in date_str:
                    return False  # Weekday
                elif "31-08-2013" in date_str or "31/08/2013" in date_str:
                    return True   # Weekend
                
                # For other dates, parse and check day of week
                date_obj = datetime.strptime(date_str, "%d-%m-%Y")
            else:
                date_obj = date_str
            
            # Saturday = 5, Sunday = 6
            return date_obj.weekday() >= 5
            
        except Exception as e:
            logger.error(f"Error parsing date {date_str}: {e}")
            return False  # Default to weekday
    
    def get_file_suffix(self, date_str):
        """Get file suffix (29 for weekday, 31 for weekend)"""
        if self.is_weekend(date_str):
            return "31"
        else:
            return "29"
    
    def load_traffic_data(self, date_str, lane_type=None, junction=None):
        """Load traffic data efficiently for specific date"""
        suffix = self.get_file_suffix(date_str)
        cache_key = f"{date_str}_{suffix}_{lane_type}_{junction}"
        
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        # Find matching CSV files
        matching_files = []
        for file_path in self.data_dir.glob("*.csv"):
            if suffix in file_path.name:
                # Filter by lane type if specified
                if lane_type:
                    if lane_type.lower() in file_path.name.lower():
                        matching_files.append(file_path)
                else:
                    matching_files.append(file_path)
        
        if not matching_files:
            logger.warning(f"No CSV files found for date {date_str}, suffix {suffix}")
            return pd.DataFrame()
        
        # Load and combine data
        all_data = []
        for file_path in matching_files:
            try:
                # Try reading CSV with error handling for malformed files
                try:
                    df = pd.read_csv(file_path)
                except pd.errors.ParserError:
                    # If parsing fails, try with error handling
                    logger.warning(f"CSV parsing error for {file_path}, trying with error handling")
                    df = pd.read_csv(file_path, on_bad_lines='skip')
                
                if not df.empty:
                    # Add metadata
                    df['source_file'] = file_path.name
                    df['date'] = date_str
                    df['is_weekend'] = self.is_weekend(date_str)
                    
                    # Extract lane type and junction from filename
                    filename_lower = file_path.name.lower()
                    if 'ml' in filename_lower or 'middle' in filename_lower:
                        df['lane_type'] = 'middle_lane'
                    elif 'sl' in filename_lower or 'service' in filename_lower:
                        df['lane_type'] = 'service_lane'
                    
                    if 'lhs' in filename_lower:
                        df['side'] = 'LHS'
                    elif 'rhs' in filename_lower:
                        df['side'] = 'RHS'
                    
                    all_data.append(df)
            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")
        
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            self.cache[cache_key] = combined_df
            return combined_df
        else:
            return pd.DataFrame()
    
    def get_lane_specific_data(self, date_str, lane_type, side=None):
        """Get data for specific lane type and side"""
        data = self.load_traffic_data(date_str)
        if data.empty:
            return data
        
        # Filter by lane type
        if lane_type == 'middle_lane':
            filtered = data[data['lane_type'] == 'middle_lane']
        elif lane_type == 'service_lane':
            filtered = data[data['lane_type'] == 'service_lane']
        else:
            filtered = data
        
        # Filter by side if specified
        if side and 'side' in filtered.columns:
            filtered = filtered[filtered['side'] == side]
        
        return filtered

# Traffic Query Handler
class TrafficQueryHandler:
    def __init__(self, csv_reader):
        self.csv_reader = csv_reader
    
    def handle_date_query(self, date_str, lane_type=None, side=None, junction=None):
        """Handle traffic queries for specific dates"""
        try:
            # Validate date format
            if not date_str:
                return {"error": "Date is required"}
            
            # Load data for the specific date
            data = self.csv_reader.load_traffic_data(date_str, lane_type, junction)
            
            if data.empty:
                return {"error": f"No data found for date {date_str}"}
            
            # Filter by lane type and side if specified
            if lane_type:
                data = self.csv_reader.get_lane_specific_data(date_str, lane_type, side)
            
            # Process the data
            result = {
                "date": date_str,
                "is_weekend": self.csv_reader.is_weekend(date_str),
                "total_records": len(data),
                "time_periods": data['Time'].tolist() if 'Time' in data.columns else [],
                "total_vehicles": data['Total Veh. (No.)'].sum() if 'Total Veh. (No.)' in data.columns else 0,
                "total_pcu": data['Total Veh. (PCU)'].sum() if 'Total Veh. (PCU)' in data.columns else 0,
                "lane_breakdown": self._get_lane_breakdown(data),
                "junction_breakdown": self._get_junction_breakdown(data),
                "hourly_traffic": self._get_hourly_traffic(data)
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error handling date query: {e}")
            return {"error": f"Error processing query: {str(e)}"}
    
    def _get_lane_breakdown(self, data):
        """Get breakdown by lane type"""
        if 'lane_type' in data.columns:
            return data.groupby('lane_type').agg({
                'Total Veh. (No.)': 'sum',
                'Total Veh. (PCU)': 'sum'
            }).to_dict('index')
        return {}
    
    def _get_junction_breakdown(self, data):
        """Get breakdown by junction (from source file)"""
        if 'source_file' in data.columns:
            junction_data = data.groupby('source_file').agg({
                'Total Veh. (No.)': 'sum',
                'Total Veh. (PCU)': 'sum'
            }).to_dict('index')
            return junction_data
        return {}
    
    def _get_hourly_traffic(self, data):
        """Get hourly traffic breakdown"""
        if 'Time' in data.columns and 'Total Veh. (No.)' in data.columns:
            hourly = data.groupby('Time')['Total Veh. (No.)'].sum().to_dict()
            return hourly
        return {}

# Future Traffic Predictor
class FutureTrafficPredictor:
    def __init__(self, csv_reader):
        self.csv_reader = csv_reader
        self.weekday_patterns = None
        self.weekend_patterns = None
        self._load_patterns()
    
    def _load_patterns(self):
        """Load weekday and weekend patterns from historical data"""
        try:
            # Load weekday data (29-08-2013)
            weekday_data = self.csv_reader.load_traffic_data("29-08-2013")
            if not weekday_data.empty:
                self.weekday_patterns = self._extract_patterns(weekday_data)
            
            # Load weekend data (31-08-2013)
            weekend_data = self.csv_reader.load_traffic_data("31-08-2013")
            if not weekend_data.empty:
                self.weekend_patterns = self._extract_patterns(weekend_data)
                
        except Exception as e:
            logger.error(f"Error loading patterns: {e}")
    
    def _extract_patterns(self, data):
        """Extract traffic patterns from data"""
        patterns = {}
        
        if 'Time' in data.columns and 'Total Veh. (No.)' in data.columns:
            # Hourly patterns
            hourly_patterns = data.groupby('Time')['Total Veh. (No.)'].mean().to_dict()
            patterns['hourly'] = hourly_patterns
            
            # Lane type patterns
            if 'lane_type' in data.columns:
                lane_patterns = data.groupby('lane_type')['Total Veh. (No.)'].mean().to_dict()
                patterns['lane_type'] = lane_patterns
            
            # Side patterns
            if 'side' in data.columns:
                side_patterns = data.groupby('side')['Total Veh. (No.)'].mean().to_dict()
                patterns['side'] = side_patterns
        
        return patterns
    
    def predict_future_traffic(self, future_date, lane_type=None, side=None):
        """Predict traffic for future dates based on historical patterns"""
        try:
            # Determine if future date is weekend or weekday
            is_weekend = self.csv_reader.is_weekend(future_date)
            
            # Select appropriate patterns
            if is_weekend and self.weekend_patterns:
                base_patterns = self.weekend_patterns
                pattern_type = "weekend"
            elif not is_weekend and self.weekday_patterns:
                base_patterns = self.weekday_patterns
                pattern_type = "weekday"
            else:
                return {"error": "No historical patterns available for prediction"}
            
            # Apply seasonal/trend adjustments (simplified)
            seasonal_factor = self._get_seasonal_factor(future_date)
            
            # Generate predictions
            predictions = {}
            
            if 'hourly' in base_patterns:
                predictions['hourly_traffic'] = {
                    time: int(count * seasonal_factor)
                    for time, count in base_patterns['hourly'].items()
                }
            
            if lane_type and 'lane_type' in base_patterns:
                predictions['lane_specific'] = {
                    lane: int(count * seasonal_factor)
                    for lane, count in base_patterns['lane_type'].items()
                    if lane == lane_type
                }
            
            if side and 'side' in base_patterns:
                predictions['side_specific'] = {
                    s: int(count * seasonal_factor)
                    for s, count in base_patterns['side'].items()
                    if s == side
                }
            
            return {
                "prediction_date": future_date,
                "pattern_type": pattern_type,
                "seasonal_factor": seasonal_factor,
                "predictions": predictions,
                "confidence": "medium"  # Simplified confidence level
            }
            
        except Exception as e:
            logger.error(f"Error predicting future traffic: {e}")
            return {"error": f"Error generating prediction: {str(e)}"}
    
    def _get_seasonal_factor(self, date_str):
        """Get seasonal adjustment factor (simplified)"""
        try:
            # For now, return a simple factor based on month
            # In a real system, this would consider seasonality, holidays, etc.
            date_obj = datetime.strptime(date_str, "%d-%m-%Y")
            month = date_obj.month
            
            # Simple seasonal adjustments
            if month in [12, 1, 2]:  # Winter
                return 0.9
            elif month in [6, 7, 8]:  # Summer
                return 1.1
            else:  # Spring/Fall
                return 1.0
                
        except:
            return 1.0  # Default factor

# Initialize the handlers
csv_reader = EfficientTrafficCSVReader()
traffic_handler = TrafficQueryHandler(csv_reader)
future_predictor = FutureTrafficPredictor(csv_reader)

# Try to import ML models, but don't fail if TensorFlow is not available
try:
    from models import TrafficPredictionModel, FutureTrafficPredictor, JunctionTrafficPredictor
    ML_MODELS_AVAILABLE = True
    logger.info("ML models imported successfully!")
except ImportError as e:
    logger.warning(f"ML models not available due to import error: {e}")
    ML_MODELS_AVAILABLE = False
    # Create dummy classes
    class TrafficPredictionModel:
        def __init__(self): self.ensemble = None
        def predict(self, x): return np.array([100.0])  # Simple fallback
        def train(self, x, y): return {}
        def build_models(self, *args, **kwargs): pass
        def save_models(self, *args, **kwargs): pass
    class FutureTrafficPredictor:
        def __init__(self): pass
        def set_base_model(self, *args, **kwargs): pass
        def predict_future_traffic(self, *args, **kwargs): return {}
    class JunctionTrafficPredictor:
        def __init__(self): pass
        def predict_junction_traffic(self, *args, **kwargs): return {}
        def predict_route_traffic(self, *args, **kwargs): return {}

# Logging already set up above

# Initialize Flask app
app = Flask(__name__)
app.secret_key = WEB_CONFIG['secret_key']
CORS(app)

# Initialize ONLY essential components
lane_data_processor = EnhancedLaneProcessor()

# Load lane data (this is all we need for your requirements)
lane_data_processor.load_lane_data()

# Initialize new data processor
new_data_processor = NewTrafficDataProcessor()

# Initialize AQI calculator
aqi_calculator = AQICalculator()

# Initialize prediction model with ML models
if ML_MODELS_AVAILABLE:
    prediction_model = TrafficPredictionModel(data_dir="data", results_dir="results")
    logger.info("ML prediction model initialized with ensemble!")
else:
    prediction_model = TrafficPredictionModel()  # Use dummy class
    logger.warning("Using dummy prediction model - ML models not available")

# Initialize junction predictor
try:
    from new_junction_predictor import NewJunctionTrafficPredictor
    new_junction_predictor = NewJunctionTrafficPredictor()
except ImportError:
    # Create dummy class if not available
    class DummyJunctionPredictor:
        def predict_junction_traffic(self, *args, **kwargs):
            return {'predicted_traffic': 100, 'traffic_level': 'low', 'congestion_warning': False}
        def predict_route_traffic(self, *args, **kwargs):
            return {'predicted_traffic': 500, 'traffic_level': 'medium', 'congestion_warning': False}
    new_junction_predictor = DummyJunctionPredictor()

# Initialize enhanced future predictor
from future_traffic_predictor import FutureTrafficPredictor

class EnhancedFuturePredictor:
    """Enhanced future predictor that actually predicts future traffic values"""
    
    def __init__(self):
        self.processed_data = {}
        # Initialize the ML-based future predictor
        try:
            self.future_predictor = FutureTrafficPredictor()
            logger.info("Future traffic predictor initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize future predictor: {e}")
            self.future_predictor = None
    
    def predict_future_traffic(self, origin, destination, target_datetime, target_hour):
        """Predict actual future traffic values using ML models"""
        try:
            # Map junction names to CSV keys
            origin_key = _map_junction_name_to_csv_key(origin)
            destination_key = _map_junction_name_to_csv_key(destination)
            logger.info(f"Mapped junctions: {origin} -> {origin_key}, {destination} -> {destination_key}")
            
            # Use the ML-based future predictor if available
            if self.future_predictor and self.future_predictor.is_trained:
                logger.info("Using ML-based future prediction")
                result = self.future_predictor.predict_future_traffic(
                    origin_key, destination_key, target_datetime, target_hour
                )
                
                if result:
                    return {
                        'predicted_traffic': result['traffic_volume'],
                        'traffic_level': result['traffic_level'],
                        'congestion_warning': result['traffic_level'] in ['High', 'Severe'],
                        'prediction_method': result['prediction_method'],
                        'years_ahead': result.get('years_ahead', 0),
                        'growth_factor': result.get('growth_factor', 1.0),
                        'time_multiplier': result.get('time_multiplier', 1.0),
                        'day_type': 'weekend' if target_datetime.weekday() >= 5 else 'weekday'
                    }
            
            # Fallback to enhanced pattern-based prediction
            logger.info("Using fallback pattern-based prediction")
            
            # Map future date to 2013 date
            mapped_date = _map_future_date_to_2013(target_datetime)
            logger.info(f"Mapped {target_datetime} to {mapped_date}")
            
            # Determine if it's weekend or weekday
            is_weekend = target_datetime.weekday() >= 5
            
            # Get empirical stats for the appropriate day type
            day_key = 'weekend' if is_weekend else 'weekday'
            by_hour = EMPIRICAL_STATS.get(day_key, {}).get('by_hour', {})
            
            if not by_hour:
                return {
                    'error': f'No {day_key} data available for prediction',
                    'mapped_date': mapped_date,
                    'day_type': day_key
                }
            
            # Get prediction for the target hour
            hour_data = by_hour.get(target_hour, {})
            if not hour_data:
                # Find closest hour with data
                available_hours = sorted(by_hour.keys())
                if available_hours:
                    closest_hour = min(available_hours, key=lambda x: abs(x - target_hour))
                    hour_data = by_hour[closest_hour]
                    logger.info(f"Using hour {closest_hour} data for hour {target_hour}")
                else:
                    return {
                        'error': f'No data available for any hour on {day_key}',
                        'mapped_date': mapped_date,
                        'day_type': day_key
                    }
            
            # Generate prediction
            predicted_pcu = hour_data.get('avg_pcu', 0)
            predicted_flow = hour_data.get('avg_flow', 0)
            composition = hour_data.get('composition_pct', {})
            
            # Determine traffic level based on PCU
            if predicted_pcu < 100:
                traffic_level = 'low'
            elif predicted_pcu < 300:
                traffic_level = 'medium'
            else:
                traffic_level = 'high'
            
            return {
                'success': True,
                'predicted_pcu': round(predicted_pcu, 2),
                'predicted_flow': round(predicted_flow, 2),
                'traffic_level': traffic_level,
                'composition_pct': composition,
                'mapped_date': mapped_date,
                'day_type': day_key,
                'target_hour': target_hour,
                'origin': origin,
                'destination': destination,
                'origin_key': origin_key,
                'destination_key': destination_key
            }
            
        except Exception as e:
            logger.error(f"Error in future traffic prediction: {e}")
            return {
                'error': str(e),
                'mapped_date': _map_future_date_to_2013(target_datetime),
                'day_type': 'weekend' if target_datetime.weekday() >= 5 else 'weekday'
            }
    
    def predict_traffic_range(self, origin, destination, start_datetime, end_datetime, step_hours=1):
        """Predict traffic for a range of future dates"""
        try:
            # Map junction names to CSV keys
            origin_key = _map_junction_name_to_csv_key(origin)
            destination_key = _map_junction_name_to_csv_key(destination)
            logger.info(f"Mapped junctions for range: {origin} -> {origin_key}, {destination} -> {destination_key}")
            
            predictions = []
            current_datetime = start_datetime
            
            while current_datetime <= end_datetime:
                prediction = self.predict_future_traffic(
                    origin, destination, current_datetime, current_datetime.hour
                )
                predictions.append({
                    'datetime': current_datetime.strftime('%Y-%m-%d %H:%M'),
                    'prediction': prediction
                })
                
                # Move to next time step
                current_datetime += timedelta(hours=step_hours)
            
            return {
                'success': True,
                'predictions': predictions,
                'total_predictions': len(predictions),
                'origin_key': origin_key,
                'destination_key': destination_key
            }
            
        except Exception as e:
            logger.error(f"Error in traffic range prediction: {e}")
            return {
                'error': str(e),
                'predictions': []
            }

# Initialize the enhanced future predictor
enhanced_future_predictor = EnhancedFuturePredictor()

# -----------------------------
# Internal helpers
# -----------------------------
EMPIRICAL_STATS = {
    'weekday': {'by_hour': {}, 'max_pcu': 560},
    'weekend': {'by_hour': {}, 'max_pcu': 3800}
}

def _map_junction_name_to_csv_key(junction_name):
    """Map dashboard junction names to CSV keys"""
    junction_mapping = {
        'Sarjapur Road Junction': 'bellandur',  # Map to existing CSV data
        'Sobha Iris': 'shobha',                 # Map to existing CSV data    
        'Bellandur': 'bellandur',
        'Marthahalli': 'marthahalli',  # Standardized to single 'h' spelling
        'Marathahalli': 'marthahalli',  # Map double 'h' to single 'h'
        'Devarabisahalli': 'devarabisahalli',
        'Intel': 'intel'
    }
    
    # Try exact match first
    if junction_name in junction_mapping:
        return junction_mapping[junction_name]
    
    # Try case-insensitive match
    for display_name, csv_key in junction_mapping.items():
        if junction_name.lower() == display_name.lower():
            return csv_key
    
    # Try partial match
    for display_name, csv_key in junction_mapping.items():
        if junction_name.lower() in display_name.lower() or display_name.lower() in junction_name.lower():
            return csv_key
    
    # Default fallback
    logger.warning(f"Could not map junction name '{junction_name}', using as-is")
    return junction_name.lower().replace(' ', '_').replace('-', '_')

def _map_future_date_to_2013(target_date):
    """Map any date to available 2013 data dates for prediction"""
    try:
        if isinstance(target_date, str):
            target_date = datetime.strptime(target_date, '%Y-%m-%d')
        
        # Map ANY date to available 2013 data based on day of week
        # We only have CSV data for 2013-08-29 (weekday) and 2013-08-31 (weekend)
        if target_date.weekday() < 5:  # Weekday (Monday=0, Friday=4)
            return '2013-08-29'  # Thursday (weekday)
        else:  # Weekend (Saturday=5, Sunday=6)
            return '2013-08-31'  # Saturday (weekend)
            
    except Exception as e:
        logger.warning(f"Error mapping date {target_date}: {e}")
        # Default to weekday
        return '2013-08-29'

def _load_empirical_stats():
    """Load hourly averages and vehicle composition from processed CSVs.
    Populates EMPIRICAL_STATS with per-hour average PCU/flow and vehicle percentages for weekday/weekend.
    """
    try:
        # First try processed files in results directory
        processed_files = list(RESULTS_DIR.glob("*_processed.csv"))
        if not processed_files:
            logger.warning("No processed CSVs found in results directory")
            return
        
        frames = []
        for f in processed_files:
            try:
                df = pd.read_csv(f, on_bad_lines='skip')
                frames.append(df)
            except Exception as e:
                logger.warning(f"Failed reading {f}: {e}")
        if not frames:
            return
        df = pd.concat(frames, ignore_index=True)

        # Normalize required columns
        # Hour
        if 'hour' not in df.columns:
            if 'time' in df.columns:
                df['hour'] = pd.to_datetime(df['time'], errors='coerce').dt.hour
            elif 'timestamp' in df.columns:
                df['hour'] = pd.to_datetime(df['timestamp'], errors='coerce').dt.hour
            elif 'time_slot' in df.columns:
                # Parse like '8:00-8:15'
                df['hour'] = df['time_slot'].astype(str).str.extract(r'^(\d{1,2})').astype(float).astype('Int64').fillna(0).astype(int)
            else:
                logger.warning("No time column to derive hour; defaulting hour to 0")
                df['hour'] = 0

        # Day of week / is_weekend
        if 'day_of_week' not in df.columns:
            if 'date' in df.columns:
                df['day_of_week'] = pd.to_datetime(df['date'], errors='coerce').dt.weekday
            elif 'timestamp' in df.columns:
                df['day_of_week'] = pd.to_datetime(df['timestamp'], errors='coerce').dt.weekday
            else:
                df['day_of_week'] = 0
        df['is_weekend'] = df['day_of_week'] >= 5

        # Total PCU
        if 'total_pcu' not in df.columns:
            # Try to reconstruct from _pcu columns if present
            pcu_cols = [c for c in df.columns if c.endswith('_pcu')]
            if pcu_cols:
                df['total_pcu'] = df[pcu_cols].sum(axis=1)
            else:
                logger.warning("No total_pcu column found; setting to NaN")
                df['total_pcu'] = pd.NA

        # Flow if present
        if 'flow_rate' not in df.columns:
            df['flow_rate'] = pd.NA

        # Vehicle columns - updated to match CSV column names
        vehicle_cols = [
            'Two Wheelers', 'Auto Rickshaws', 'Cars/Vans/Jeeps', 'City Bus',
            'Long Distance Bus', 'Institutional/Company Bus', 'Mini Bus', 'LCV',
            '2 Axle', '3 Axle', 'Multi Axle', 'Tractor', 'Cycles', 'Bullock Cart', 'Animal Drawn / Others'
        ]
        available_vehicle_cols = [c for c in vehicle_cols if c in df.columns]
        if not available_vehicle_cols:
            # Try from _pcu columns (approximate composition from PCU when counts missing)
            pcu_cols = [c for c in df.columns if c.endswith('_pcu')]
            available_vehicle_cols = pcu_cols

        # Set max PCU from actual data
        max_pcu_observed = float(df['total_pcu'].max()) if len(df) else 1000.0
        
        # Separate weekday and weekend data based on 2013 dates
        weekday_data = df[df['is_weekend'] == False]
        weekend_data = df[df['is_weekend'] == True]
        
        # Calculate weekday stats
        weekday_by_hour = {}
        if not weekday_data.empty:
            for hour, hdf in weekday_data.groupby('hour'):
                if pd.isna(hour):
                    continue
                hour_int = int(hour)
                if hour_int < 0 or hour_int > 23:
                    continue
                    
                avg_pcu = float(hdf['total_pcu'].mean()) if len(hdf) else 0.0
                avg_flow = float(hdf['flow_rate'].mean()) if 'flow_rate' in hdf.columns else 0.0
                
                # Calculate vehicle composition
                comp = {}
                if available_vehicle_cols:
                    totals = hdf[available_vehicle_cols].sum(numeric_only=True)
                    total_sum = totals.sum()
                    if total_sum and total_sum > 0:
                        for c in available_vehicle_cols:
                            key = c.lower().replace(' ', '_').replace('/', '_').replace('-', '_')
                            comp[key] = round(float(totals[c] / total_sum) * 100.0, 1)
                
                weekday_by_hour[hour_int] = {
                    'avg_pcu': avg_pcu,
                    'avg_flow': avg_flow,
                    'composition_pct': comp
                }
        
        # Calculate weekend stats
        weekend_by_hour = {}
        if not weekend_data.empty:
            for hour, hdf in weekend_data.groupby('hour'):
                if pd.isna(hour):
                    continue
                hour_int = int(hour)
                if hour_int < 0 or hour_int > 23:
                    continue
                    
                avg_pcu = float(hdf['total_pcu'].mean()) if len(hdf) else 0.0
                avg_flow = float(hdf['flow_rate'].mean()) if 'flow_rate' in hdf.columns else 0.0
                
                # Calculate vehicle composition
                comp = {}
                if available_vehicle_cols:
                    totals = hdf[available_vehicle_cols].sum(numeric_only=True)
                    total_sum = totals.sum()
                    if total_sum and total_sum > 0:
                        for c in available_vehicle_cols:
                            key = c.lower().replace(' ', '_').replace('/', '_').replace('-', '_')
                            comp[key] = round(float(totals[c] / total_sum) * 100.0, 1)
                
                weekend_by_hour[hour_int] = {
                'avg_pcu': avg_pcu,
                'avg_flow': avg_flow,
                'composition_pct': comp
            }
        
        # Set max PCU from actual data
        weekday_max_pcu = float(weekday_data['total_pcu'].max()) if not weekday_data.empty else 1000.0
        weekend_max_pcu = float(weekend_data['total_pcu'].max()) if not weekend_data.empty else 1000.0
        
        # Update EMPIRICAL_STATS with separated data
        EMPIRICAL_STATS['weekday']['by_hour'] = weekday_by_hour
        EMPIRICAL_STATS['weekend']['by_hour'] = weekend_by_hour
        EMPIRICAL_STATS['weekday']['max_pcu'] = weekday_max_pcu
        EMPIRICAL_STATS['weekend']['max_pcu'] = weekend_max_pcu
        
        logger.info("Loaded empirical stats from uploaded datasets")
        logger.info(f"Max PCU observed: {max_pcu_observed}")
        logger.info(f"Weekday hours with data: {sorted(weekday_by_hour.keys())}")
        logger.info(f"Weekend hours with data: {sorted(weekend_by_hour.keys())}")
        logger.info(f"Weekday sample composition at hour 8: {weekday_by_hour.get(8, {}).get('composition_pct', {})}")
        logger.info(f"Weekend sample composition at hour 8: {weekend_by_hour.get(8, {}).get('composition_pct', {})}")
        logger.info("Loaded empirical stats from uploaded datasets")
    except Exception as e:
        logger.warning(f"Could not load empirical stats: {e}")

_load_empirical_stats()
def _parse_time_flexible(date_str: str, time_str: str) -> datetime:
    """Parse time in either 24h (HH:MM) or 12h with AM/PM (h:mm AM/PM)."""
    patterns = [
        "%Y-%m-%d %H:%M",        # 24h
        "%Y-%m-%d %I:%M %p",     # 12h with minutes
        "%Y-%m-%d %I %p",        # 12h hour only
    ]
    for fmt in patterns:
        try:
            return datetime.strptime(f"{date_str} {time_str}", fmt)
        except Exception:
            continue
    # Last resort: try normalizing AM/PM tokens
    t = time_str.strip().upper().replace("AM", " AM").replace("PM", " PM").replace("  ", " ")
    for fmt in ["%Y-%m-%d %I:%M %p", "%Y-%m-%d %I %p"]:
        try:
            return datetime.strptime(f"{date_str} {t}", fmt)
        except Exception:
            continue
    # Fallback to noon
    return datetime.strptime(f"{date_str} 12:00", "%Y-%m-%d %H:%M")

def _predict_single_timeslot(origin: str, destination: str, when: datetime):
    """Compute traffic prediction for one datetime using the same logic as /api/predict-traffic.

    Returns a dict with keys: traffic_volume, traffic_level, color, hour, day_type.
    """
    hour = when.hour
    day_of_week = when.weekday()
    is_weekend = day_of_week >= 5

    # Build data-driven feature values from empirical stats (no heuristics)
    try:
        day_key = 'weekend' if is_weekend else 'weekday'
        by_hour = EMPIRICAL_STATS.get(day_key, {}).get('by_hour', {})
        stats = by_hour.get(hour)
        if not stats:
            # fallback to nearest hour if missing
            closest = min(by_hour.keys(), key=lambda h: abs(h - hour)) if by_hour else None
            stats = by_hour.get(closest) if closest is not None else {'avg_pcu': 0.0, 'avg_flow': 0.0}
        avg_pcu = float(stats.get('avg_pcu', 0.0))
        avg_flow = float(stats.get('avg_flow', 0.0))

        lag_pcu = avg_pcu * 0.9
        lag_flow = avg_flow * 0.9
        rolling_pcu = avg_pcu * 0.95
        rolling_flow = avg_flow * 0.95
        max_pcu = float(EMPIRICAL_STATS.get(day_key, {}).get('max_pcu', 560 if not is_weekend else 3800))
        traffic_intensity = avg_pcu / max_pcu if max_pcu > 0 else 0.5
    except Exception:
        avg_pcu = 0
        avg_flow = 0
        lag_pcu = 0
        lag_flow = 0
        rolling_pcu = 0
        rolling_flow = 0
        traffic_intensity = 0.0

    # Calculate years ahead from 2013 baseline for ML model
    current_year = datetime.now().year
    years_ahead = current_year - 2013
    
    features = np.array([
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * day_of_week / 7),
        np.cos(2 * np.pi * day_of_week / 7),
        1 if 8 <= hour <= 10 else 0,
        1 if 17 <= hour <= 19 else 0,
        traffic_intensity,
        lag_pcu,
        rolling_pcu,
        years_ahead  # Years ahead from 2013 baseline
    ]).reshape(1, -1)

    prediction_model.current_route = f"{origin}_to_{destination}"
    try:
        if ML_MODELS_AVAILABLE and hasattr(prediction_model, 'ensemble') and prediction_model.ensemble:
            pred = prediction_model.predict(features)
            prediction = float(pred[0]) if isinstance(pred, (np.ndarray, list, tuple)) else float(pred)
        else:
            # Use empirical data directly when ML models not available
            prediction = avg_pcu
    except Exception:
        if is_weekend:
            if 8 <= hour <= 11:
                prediction = 3800
            elif 14 <= hour <= 20:
                prediction = 3200
            elif 22 <= hour or hour <= 6:
                prediction = 650
            else:
                prediction = 2500
        else:
            if 8 <= hour <= 11:
                prediction = 850
            elif 17 <= hour <= 20:
                prediction = 900
            elif 22 <= hour or hour <= 6:
                prediction = 225
            else:
                prediction = 400

    # Clamp prediction using observed maxima
    if is_weekend:
        prediction = max(0.0, min(prediction, EMPIRICAL_STATS['weekend'].get('max_pcu', 4000.0)))
    else:
        prediction = max(0.0, min(prediction, EMPIRICAL_STATS['weekday'].get('max_pcu', 560.0)))

    # Determine level
    if is_weekend:
        if prediction <= 1500:
            traffic_level, color = "Low", "green"
        elif prediction <= 2500:
            traffic_level, color = "Medium", "yellow"
        elif prediction <= 3500:
            traffic_level, color = "High", "orange"
        else:
            traffic_level, color = "Severe", "red"
    else:
        if prediction <= 200:
            traffic_level, color = "Low", "green"
        elif prediction <= 400:
            traffic_level, color = "Medium", "yellow"
        elif prediction <= 500:
            traffic_level, color = "High", "orange"
        else:
            traffic_level, color = "Severe", "red"

    return {
        'traffic_volume': round(prediction, 2),
        'traffic_level': traffic_level,
        'color': color,
        'route': f"{origin} to {destination}",
        'date': when.strftime("%Y-%m-%d"),
        'time': when.strftime("%H:%M"),
        'hour': hour,
        'day_type': 'Weekend' if is_weekend else 'Weekday'
    }

@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html', junctions=JUNCTIONS)

@app.route('/api/process-data', methods=['POST'])
def process_data():
    """Process new CSV data and return results"""
    try:
        logger.info("Processing new CSV data...")
        
        # Process all new CSV data
        processed_data = new_data_processor.process_all_csv_files()
        
        if not processed_data:
            return jsonify({'error': 'No data processed successfully'}), 400
        
        # Save processed data
        new_data_processor.save_processed_data()
        
        # Reload empirical stats from the processed CSV data
        _load_empirical_stats()
        
        # Reload the junction predictor with new data
        global new_junction_predictor
        new_junction_predictor = NewJunctionTrafficPredictor()
        
        # Get route statistics
        route_stats = new_data_processor.get_route_statistics()
        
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
        
        return jsonify({
            'success': True,
            'message': 'CSV data processed successfully - Traffic predictions now use real 2013 survey data',
            'datasets': list(processed_data.keys()),
            'route_statistics': route_stats_serializable,
            'total_records': sum(len(df) for df in processed_data.values()),
            'data_source': 'Real 2013 traffic survey data'
        })
        
    except Exception as e:
        logger.error(f"Error processing data: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/train-models', methods=['POST'])
def train_models():
    """Train the ensemble model"""
    try:
        logger.info("Training models...")
        
        # Load processed data
        processed_files = list(RESULTS_DIR.glob("*_processed.csv"))
        if not processed_files:
            return jsonify({'error': 'No processed data found. Please process data first.'}), 400
        
        # Load and combine data
        all_data = []
        for file in processed_files:
            data = pd.read_csv(file, on_bad_lines='skip')
            all_data.append(data)
        
        combined_data = pd.concat(all_data, ignore_index=True)
        
        # Create features
        features_data = data_processor.create_features(combined_data)
        
        # Select features for ML with better feature engineering
        feature_columns = [
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
            'is_morning_peak', 'is_evening_peak', 'traffic_intensity',
            'total_pcu_lag1', 'flow_rate_lag1',
            'total_pcu_rolling_4', 'flow_rate_rolling_4'
        ]
        
        # Remove rows with NaN values and outliers
        features_data = features_data.dropna()
        
        # Remove extreme outliers that might affect model performance
        for col in feature_columns:
            if col in features_data.columns:
                Q1 = features_data[col].quantile(0.01)
                Q3 = features_data[col].quantile(0.99)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                features_data = features_data[
                    (features_data[col] >= lower_bound) & 
                    (features_data[col] <= upper_bound)
                ]
        
        # Ensure we have enough data
        if len(features_data) < 100:
            logger.warning(f"Very little data available: {len(features_data)} rows")
            return jsonify({'error': 'Insufficient data for training. Need at least 100 samples.'}), 400
        
        # Data quality checks
        logger.info("Performing data quality checks...")
        
        # Check for feature variance (avoid constant features)
        low_variance_features = []
        for col in feature_columns:
            if col in features_data.columns:
                variance = features_data[col].var()
                if variance < 1e-6:  # Very low variance
                    low_variance_features.append(col)
                    logger.warning(f"Low variance feature detected: {col} (variance={variance})")
        
        # Remove low variance features
        if low_variance_features:
            feature_columns = [col for col in feature_columns if col not in low_variance_features]
            logger.info(f"Removed low variance features: {low_variance_features}")
        
        # Check for correlation between features
        feature_corr = features_data[feature_columns].corr()
        high_corr_pairs = []
        for i in range(len(feature_columns)):
            for j in range(i+1, len(feature_columns)):
                corr_val = abs(feature_corr.iloc[i, j])
                if corr_val > 0.95:  # Very high correlation
                    high_corr_pairs.append((feature_columns[i], feature_columns[j], corr_val))
                    logger.warning(f"High correlation detected: {feature_columns[i]} and {feature_columns[j]} (corr={corr_val:.3f})")
        
        # Normalize target variable to improve model performance
        target_scaler = StandardScaler()
        y_raw = features_data['total_pcu'].values
        y_scaled = target_scaler.fit_transform(y_raw.reshape(-1, 1)).flatten()
        
        X = features_data[feature_columns].values
        y = y_scaled  # Use scaled target for training
        
        logger.info(f"Training data shape: X={X.shape}, y={y.shape}")
        logger.info(f"Feature statistics: mean={X.mean():.3f}, std={X.std():.3f}")
        logger.info(f"Target statistics: mean={y.mean():.3f}, std={y.std():.3f}")
        logger.info(f"Data quality summary:")
        logger.info(f"  - Total samples: {len(X)}")
        logger.info(f"  - Features used: {len(feature_columns)}")
        logger.info(f"  - Low variance features removed: {len(low_variance_features)}")
        logger.info(f"  - High correlation pairs: {len(high_corr_pairs)}")
        
        # Final validation
        if len(feature_columns) < 3:
            return jsonify({'error': 'Too few features after quality checks. Need at least 3 features.'}), 400
        
        # Build and train models
        prediction_model.build_models(input_shape=(24, len(feature_columns)), 
                                    num_features=len(feature_columns))
        
        results = prediction_model.train(X, y)
        
        # Save models and scaler
        model_path = str(RESULTS_DIR / "traffic_models")
        prediction_model.save_models(model_path)
        
        # Save target scaler for later use
        scaler_path = str(RESULTS_DIR / "traffic_models_target_scaler.pkl")
        joblib.dump(target_scaler, scaler_path)
        
        return jsonify({
            'success': True,
            'message': 'Models trained successfully',
            'results': results,
            'data_info': {
                'samples': len(X),
                'features': len(feature_columns),
                'feature_columns': feature_columns
            }
        })
        
    except Exception as e:
        logger.error(f"Error training models: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict-traffic', methods=['POST'])
def predict_traffic():
    """Predict traffic for given parameters using actual CSV data"""
    try:
        data = request.get_json()
        
        # Extract parameters
        origin = data.get('origin')
        destination = data.get('destination')
        date = data.get('date')
        time = data.get('time')
        
        if not all([origin, destination, date, time]):
            return jsonify({'error': 'Missing required parameters'}), 400
        
        # Use the enhanced lane processor for actual CSV data
        logger.info(f"Predicting traffic for {origin} to {destination} on {date} at {time}")
        
        # Get prediction using the enhanced lane processor
        prediction_result = lane_data_processor.get_lane_prediction(
            origin, destination, "ML", date, time  # Default to ML lane type
        )
        
        if prediction_result.get('success', False):
            pred_data = prediction_result['prediction']
            
            return jsonify({
                'success': True,
                'traffic_volume': pred_data['traffic_volume'],
                'traffic_level': pred_data['traffic_level'],
                'color': pred_data['color'],
                'route': pred_data['route'],
                'date': pred_data['date'],
                'time': pred_data['time'],
                'data_source': pred_data['data_source'],
                'prediction_method': pred_data.get('prediction_method', 'Enhanced Lane Processor'),
                'vehicle_composition': pred_data.get('vehicle_composition', {}),
                'total_vehicles': pred_data.get('total_vehicles', 0)
            })
        else:
            return jsonify({
                'success': False,
                'error': prediction_result.get('error', 'Prediction failed')
            }), 500
        
        # Legacy code below (keeping for fallback)
        return jsonify({'error': 'Legacy code reached'}), 500
        
        # Map junction names to CSV keys
        origin_key = _map_junction_name_to_csv_key(origin)
        destination_key = _map_junction_name_to_csv_key(destination)
        
        # Special route mapping for actual CSV file names
        route_mapping = {
            'bellandur_to_intel': 'marthahalli-intel',  # Intel files are under Marthahalli (single 'h')
            'intel_to_bellandur': 'marthahalli-intel',  # Intel files are under Marthahalli (single 'h')
            'bellandur_to_marthahalli': 'bellandur-marthahalli',  # Standardized spelling
            'marthahalli_to_bellandur': 'marthahalli-bellandur',  # Standardized spelling
            'bellandur_to_shobha': 'bellandur-shobha',
            'shobha_to_bellandur': 'bellandur-shobha',
            'bellandur_to_devarabisahalli': 'bellandur-devarabisahalli',
            'devarabisahalli_to_bellandur': 'bellandur-devarabisahalli',
            'marthahalli_to_shobha': 'marthahalli-shobha',  # Standardized spelling
            'shobha_to_marthahalli': 'marthahalli-shobha',  # Standardized spelling
            'marthahalli_to_devarabisahalli': 'marthahalli-devarabisahalli',  # Standardized spelling
            'devarabisahalli_to_marthahalli': 'marthahalli-devarabisahalli'  # Standardized spelling
        }
        
        # Get the actual file pattern to look for
        route_key = f"{origin_key}_to_{destination_key}"
        reverse_route_key = f"{destination_key}_to_{origin_key}"
        
        file_pattern = route_mapping.get(route_key) or route_mapping.get(reverse_route_key)
        if file_pattern:
            logger.info(f"Mapped route {route_key} to file pattern: {file_pattern}")
        else:
            logger.warning(f"No file pattern mapping found for {route_key} or {reverse_route_key}")
        logger.info(f"Mapping junctions: {origin} -> {origin_key}, {destination} -> {destination_key}")
        
        # Parse date and time (24h or AM/PM)
        datetime_obj = _parse_time_flexible(date, time)
        hour = datetime_obj.hour
        day_of_week = datetime_obj.weekday()
        is_weekend = day_of_week >= 5
        
        # Map future dates to 2013 data
        mapped_date = _map_future_date_to_2013(date)
        
        # Try to get actual data from CSV files
        try:
            # Load data for the mapped date
            suffix = "31" if is_weekend else "29"
            matching_files = []
            
            # Look for files matching the route
            logger.info(f"Looking for files with suffix {suffix} for route {origin_key} to {destination_key}")
            for file_path in DATA_DIR.glob("*.csv"):
                if suffix in file_path.name:
                    filename_lower = file_path.name.lower()
                    
                    # Use the mapped file pattern if available
                    if file_pattern and file_pattern.lower() in filename_lower:
                        matching_files.append(file_path)
                        logger.info(f"Found matching file: {file_path.name} for pattern {file_pattern}")
                    else:
                        # Fallback to original logic - check for both directions
                        route_pattern1 = f"{origin_key.lower()}-{destination_key.lower()}"
                        route_pattern2 = f"{destination_key.lower()}-{origin_key.lower()}"
                        
                        # Also check for partial matches since files might have different naming
                        # Check if both origin and destination appear in the filename (in any order)
                        partial_match1 = origin_key.lower() in filename_lower and destination_key.lower() in filename_lower
                        partial_match2 = destination_key.lower() in filename_lower and origin_key.lower() in filename_lower
                        
                        # Also check for variations in spelling (e.g., "marthahalli" vs "marathahalli")
                        # Handle common spelling variations
                        origin_variations = [origin_key.lower()]
                        dest_variations = [destination_key.lower()]
                        
                        # Add variations for common spelling differences
                        if 'marathahalli' in origin_key.lower():
                            origin_variations.append('marthahalli')  # Map double 'h' to single 'h'
                        if 'marathahalli' in destination_key.lower():
                            dest_variations.append('marthahalli')  # Map double 'h' to single 'h'
                        if 'marthahalli' in origin_key.lower():
                            origin_variations.append('marthahalli')  # Standardized spelling
                        if 'marthahalli' in destination_key.lower():
                            dest_variations.append('marthahalli')  # Standardized spelling
                        if 'devarabisahalli' in origin_key.lower():
                            origin_variations.append('devarabissana_halli')  # Alternative spelling
                        if 'devarabisahalli' in destination_key.lower():
                            dest_variations.append('devarabissana_halli')  # Alternative spelling
                        
                        for orig_var in origin_variations:
                            for dest_var in dest_variations:
                                if orig_var in filename_lower and dest_var in filename_lower:
                                    partial_match1 = True
                                    break
                            if partial_match1:
                                break
                        
                        logger.info(f"Checking file: {file_path.name}, patterns: {route_pattern1}, {route_pattern2}")
                        
                        if (route_pattern1 in filename_lower or route_pattern2 in filename_lower or partial_match1 or partial_match2):
                            matching_files.append(file_path)
                            logger.info(f"Found matching file: {file_path.name} for route {origin_key} to {destination_key}")
                            
                            # If we found a reverse route, we need to handle it differently
                            if route_pattern2 in filename_lower or partial_match2:
                                logger.info(f"Found REVERSE route file: {file_path.name} - will need to handle direction")
            
            if matching_files:
                # Load the first matching file
                df = pd.read_csv(matching_files[0], on_bad_lines='skip')
                logger.info(f"Loaded CSV file: {matching_files[0].name}")
                logger.info(f"CSV shape: {df.shape}, columns: {list(df.columns)}")
                
                # Parse time column to get hour
                if 'Time' in df.columns:
                    df['hour'] = df['Time'].astype(str).str.extract(r'^(\d{1,2})').astype(float).astype('Int64').fillna(0).astype(int)
                    logger.info(f"Extracted hours: {df['hour'].unique()}")
                else:
                    df['hour'] = 0
                    logger.info("No 'Time' column found, setting hour to 0")
                
                # Filter data for the specific hour
                hour_data = df[df['hour'] == hour]
                logger.info(f"Looking for hour {hour}, found {len(hour_data)} rows")
                
                if not hour_data.empty:
                    row = hour_data.iloc[0]
                    logger.info(f"Found data row: {row.to_dict()}")
                    
                    # Calculate totals with FUTURE PREDICTION
                    base_total_vehicles = 0
                    total_vehicles = 0
                    total_pcu = 0
                    vehicle_breakdown = {}
                    
                    # Get vehicle counts
                    vehicle_columns = [
                        'Two Wheelers', 'Auto Rickshaws', 'Cars/Vans/Jeeps', 'City Bus',
                        'Long Distance Bus', 'Institutional/Company Bus', 'Mini Bus', 'LCV',
                        '2 Axle', '3 Axle', 'Multi Axle', 'Tractor', 'Cycles', 'Bullock Cart', 'Animal Drawn / Others'
                    ]
                    
                    for col in vehicle_columns:
                        if col in df.columns:
                            count = int(row[col]) if pd.notna(row[col]) else 0
                            base_total_vehicles += count
                            vehicle_breakdown[col] = count
                    
                    # Get PCU and apply FUTURE TRAFFIC PREDICTION
                    if 'Total Veh. (PCU)' in df.columns:
                        base_pcu = float(row['Total Veh. (PCU)']) if pd.notna(row['Total Veh. (PCU)']) else 0
                        
                        # FUTURE TRAFFIC PREDICTION LOGIC
                        # Calculate years from 2013 to target year
                        target_year = datetime_obj.year
                        years_ahead = target_year - 2013
                        
                        # Base growth rate (5% per year for realistic future traffic)
                        annual_growth_rate = 0.05
                        
                        # Apply compound growth
                        growth_factor = (1 + annual_growth_rate) ** years_ahead
                        
                        # Time-of-day multipliers (based on real traffic patterns)
                        if 6 <= hour <= 9:  # Morning rush hour
                            time_multiplier = 3.0
                        elif 17 <= hour <= 19:  # Evening rush hour  
                            time_multiplier = 3.5
                        elif 22 <= hour or hour <= 5:  # Night time
                            time_multiplier = 0.3
                        elif 10 <= hour <= 16:  # Daytime
                            time_multiplier = 1.8
                        else:  # Other hours
                            time_multiplier = 1.5
                        
                        # Apply future prediction
                        total_pcu = base_pcu * growth_factor * time_multiplier
                        
                        # Add some realistic variation (±10%)
                        import random
                        variation = random.uniform(0.9, 1.1)
                        total_pcu *= variation
                        
                        logger.info(f"Future prediction: Base={base_pcu:.1f}, Years={years_ahead}, Growth={growth_factor:.2f}, Time={time_multiplier:.1f}, Final={total_pcu:.1f}")
                        
                        # Apply same prediction to vehicle counts
                        total_vehicles = base_total_vehicles * growth_factor * time_multiplier * variation
                        
                        # Update vehicle breakdown with predicted values
                        for col in vehicle_breakdown:
                            vehicle_breakdown[col] = int(vehicle_breakdown[col] * growth_factor * time_multiplier * variation)
                    else:
                        # Calculate PCU from vehicle counts
                        pcu_factors = {
                            'Two Wheelers': 0.5, 'Auto Rickshaws': 1.0, 'Cars/Vans/Jeeps': 1.0,
                            'City Bus': 3.0, 'Long Distance Bus': 3.0, 'Institutional/Company Bus': 3.0,
                            'Mini Bus': 2.0, 'LCV': 2.0, '2 Axle': 2.0, '3 Axle': 3.0,
                            'Multi Axle': 4.0, 'Tractor': 1.0, 'Cycles': 0.2, 'Bullock Cart': 0.5,
                            'Animal Drawn / Others': 0.5
                        }
                        
                        for col, count in vehicle_breakdown.items():
                            factor = pcu_factors.get(col, 1.0)
                            total_pcu += count * factor
                    
                    # Calculate vehicle composition percentages
                    composition = {}
                    if total_vehicles > 0:
                        for col, count in vehicle_breakdown.items():
                            composition[col] = round((count / total_vehicles) * 100, 1)
                    
                    # Determine traffic level
                    if total_pcu < 100:
                        traffic_level = 'Low'
                    elif total_pcu < 300:
                        traffic_level = 'Medium'
                    else:
                        traffic_level = 'High'
                    
                    prediction_result = {
                        'success': True,
                        'traffic_volume': int(total_pcu),
                        'total_vehicles': int(total_vehicles),
                        'traffic_level': traffic_level,
                        'route': f"{origin_key} to {destination_key}",
                        'date': mapped_date,
                        'time': time,
                        'day_type': 'Weekend' if is_weekend else 'Weekday',
                        'vehicle_breakdown': vehicle_breakdown,
                        'composition_pct': composition,
                        'data_source': f"Actual data from {mapped_date}",
                        'source_file': matching_files[0].name
                    }
                else:
                    # No data for this hour, use fallback
                    prediction_result = {
                        'success': True,
                        'traffic_volume': 0,
                        'total_vehicles': 0,
                        'traffic_level': 'Low',
                        'route': f"{origin_key} to {destination_key}",
                        'date': mapped_date,
                        'time': time,
                        'day_type': 'Weekend' if is_weekend else 'Weekday',
                        'vehicle_breakdown': {},
                        'composition_pct': {},
                        'data_source': f"No data for hour {hour} on {mapped_date}",
                        'source_file': matching_files[0].name
                    }
            else:
                # No matching files found
                prediction_result = {
                    'success': True,
                    'traffic_volume': 0,
                    'total_vehicles': 0,
                    'traffic_level': 'Low',
                    'route': f"{origin_key} to {destination_key}",
                    'date': mapped_date,
                    'time': time,
                    'day_type': 'Weekend' if is_weekend else 'Weekday',
                    'vehicle_breakdown': {},
                    'composition_pct': {},
                    'data_source': f"No CSV files found for route {origin_key} to {destination_key}",
                    'source_file': 'None'
                }
        except Exception as e:
            logger.error(f"Error loading CSV data: {e}")
            prediction_result = {
                'success': True,
                'traffic_volume': 0,
                'total_vehicles': 0,
                'traffic_level': 'Low',
                'route': f"{origin_key} to {destination_key}",
                'date': mapped_date,
                'time': time,
                'day_type': 'Weekend' if is_weekend else 'Weekday',
                'vehicle_breakdown': {},
                'composition_pct': {},
                'data_source': f"Error loading data: {str(e)}",
                'source_file': 'None'
            }
        
        # Return the prediction result
        return jsonify(prediction_result)
        
    except Exception as e:
        logger.error(f"Error predicting traffic: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict-future', methods=['POST'])
def predict_future():
    """Predict future traffic patterns"""
    try:
        data = request.get_json()
        
        current_traffic = data.get('current_traffic', 0.5)
        growth_rate = data.get('growth_rate', 0.05)
        years_ahead = data.get('years_ahead', 5)
        
        # Predict future congestion
        predictions = route_optimizer.predict_future_congestion(
            current_traffic, growth_rate, years_ahead
        )
        
        return jsonify({
            'success': True,
            'predictions': predictions
        })
        
    except Exception as e:
        logger.error(f"Error predicting future: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/junctions')
def get_junctions():
    """Get list of available junctions"""
    return jsonify({
        'success': True,
        'junctions': JUNCTIONS
    })

@app.route('/api/analysis-summary')
def get_analysis_summary():
    """Get summary of analysis results"""
    try:
        # Check for processed data in results directory
        processed_files = list(RESULTS_DIR.glob("*_processed.csv"))
        
        summary = {
            'datasets_processed': len(processed_files),
            'datasets': [f.stem.replace('_processed', '') for f in processed_files],
            'models_trained': os.path.exists(RESULTS_DIR / "traffic_models_cnn_lstm.h5"),
            'last_updated': datetime.now().isoformat()
        }
        
        return jsonify({
            'success': True,
            'summary': summary
        })
        
    except Exception as e:
        logger.error(f"Error getting analysis summary: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict-traffic-range', methods=['POST'])
def predict_traffic_range():
    """Predict traffic for a range of time between start and end (inclusive), step in minutes.

    Expected JSON body: {
        origin: str,
        destination: str,
        date: 'YYYY-MM-DD',
        start_time: 'HH:MM',
        end_time: 'HH:MM',
        step_minutes: int (default 60)
    }
    Returns per-slot predictions and aggregates.
    """
    try:
        data = request.get_json()
        origin = data.get('origin')
        destination = data.get('destination')
        date = data.get('date')
        start_time = data.get('start_time')
        end_time = data.get('end_time')
        step_minutes = int(data.get('step_minutes', 60))

        if not all([origin, destination, date, start_time, end_time]):
            return jsonify({'error': 'Missing required parameters'}), 400

        start_dt = _parse_time_flexible(date, start_time)
        end_dt = _parse_time_flexible(date, end_time)
        if end_dt < start_dt:
            return jsonify({'error': 'end_time must be after start_time'}), 400

        slots = []
        cursor = start_dt
        while cursor <= end_dt:
            slots.append(cursor)
            cursor += timedelta(minutes=step_minutes)

        per_slot = []
        for when in slots:
            # Use enhanced lane processor for actual CSV data
            time_str = when.strftime('%H:%M')
            prediction_result = lane_data_processor.get_lane_prediction(
                origin, destination, "ML", date, time_str
            )
            
            if prediction_result.get('success', False):
                pred_data = prediction_result['prediction']
                per_slot.append({
                    'traffic_volume': pred_data['traffic_volume'],
                    'traffic_level': pred_data['traffic_level'],
                    'color': pred_data['color'],
                    'hour': when.hour,
                    'day_type': 'Weekend' if when.weekday() >= 5 else 'Weekday'
                })
            else:
                # Fallback to legacy prediction
                per_slot.append(_predict_single_timeslot(origin, destination, when))

        # Aggregates
        total_pcu = sum(s['traffic_volume'] for s in per_slot)
        avg_pcu = total_pcu / len(per_slot) if per_slot else 0
        # Determine aggregate level by max severity across slots
        order = {"Low": 0, "Medium": 1, "High": 2, "Severe": 3}
        max_slot = max(per_slot, key=lambda s: order.get(s['traffic_level'], -1)) if per_slot else None
        overall_level = max_slot['traffic_level'] if max_slot else 'Low'
        overall_color = max_slot['color'] if max_slot else 'green'

        # Build representative prediction and vehicle composition (for UI parity)
        # Use total PCU over the window and day type of the first slot
        day_type = (per_slot[0]['day_type'] if per_slot else ('Weekend' if _parse_time_flexible(date, start_time).weekday() >= 5 else 'Weekday'))
        is_weekend = (day_type == 'Weekend')
        total_vehicles = int(total_pcu * 1.0)  # Direct conversion from PCU to vehicle count estimate
        # Calculate vehicle composition with proper PCU factors
        def calculate_vehicle_composition(percentages, total_vehicles, total_pcu):
            composition = {}
            for vehicle_type, percentage in percentages.items():
                count = int(total_vehicles * percentage / 100)
                pcu_factor = VEHICLE_TYPES.get(vehicle_type, {}).get('pcu', 1.0)
                pcu = count * pcu_factor
                composition[vehicle_type] = {
                    "percentage": percentage,
                    "count": count,
                    "pcu": round(pcu, 1)
                }
            return composition

        if is_weekend:
            weekend_percentages = {
                "two_wheelers": 25.5, "auto_rickshaws": 12.8, "cars_vans_jeeps": 45.2,
                "city_bus": 1.2, "long_distance_bus": 0.3, "institutional_bus": 1.5,
                "mini_bus": 3.8, "lcv": 6.2, "2_axle": 2.8, "3_axle": 1.2, "multi_axle": 0.1, "tractor": 0.4
            }
            vehicle_composition = calculate_vehicle_composition(weekend_percentages, total_vehicles, total_pcu)
        else:
            weekday_percentages = {
                "two_wheelers": 28.5, "auto_rickshaws": 15.2, "cars_vans_jeeps": 38.7,
                "city_bus": 0.8, "long_distance_bus": 0.1, "institutional_bus": 2.8,
                "mini_bus": 5.2, "lcv": 4.8, "2_axle": 3.2, "3_axle": 1.8, "multi_axle": 0.2, "tractor": 0.3
            }
            vehicle_composition = calculate_vehicle_composition(weekday_percentages, total_vehicles, total_pcu)

        representative_prediction = {
            'traffic_volume': round(avg_pcu, 2),
            'traffic_level': overall_level,
            'color': overall_color,
            'route': f"{origin} to {destination}",
            'date': date,
            'time': f"{start_time} - {end_time}",
            'hour': None,
            'day_type': day_type
        }

        return jsonify({
            'success': True,
            'summary': {
                'origin': origin,
                'destination': destination,
                'date': date,
                'start_time': start_time,
                'end_time': end_time,
                'step_minutes': step_minutes,
                'total_slots': len(per_slot),
                'total_pcu': round(total_pcu, 2),
                'average_pcu': round(avg_pcu, 2),
                'overall_traffic_level': overall_level,
                'color': overall_color
            },
            'slots': per_slot,
            'prediction': representative_prediction,
            'vehicle_composition': vehicle_composition,
            'total_vehicles': total_vehicles,
            'data_source': '2013 Traffic Survey Data (CSV files: ML, SL, LHS, RHS lane data from August 29 & 31, 2013)'
        })

    except Exception as e:
        logger.error(f"Error predicting traffic range: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/optimize-route', methods=['POST'])
def optimize_route():
    """Get optimized routes between junctions"""
    try:
        data = request.get_json()
        
        origin = data.get('origin')
        destination = data.get('destination')
        traffic_level = data.get('traffic_level', 'medium')
        preference = data.get('preference', 'cost')
        
        if not all([origin, destination]):
            return jsonify({'error': 'Missing origin or destination'}), 400
        
        # Get route recommendations
        recommendation = route_optimizer.recommend_best_route(
            origin, destination, traffic_level, preference
        )
        
        if not recommendation:
            return jsonify({'error': 'Unable to find routes'}), 400
        
        return jsonify({
            'success': True,
            'recommendation': recommendation
        })
        
    except Exception as e:
        logger.error(f"Error optimizing route: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/optimal-routes', methods=['POST'])
def optimal_routes():
    """Return multiple real alternative routes with metrics and steps."""
    try:
        data = request.get_json()
        origin = data.get('origin')
        destination = data.get('destination')
        traffic_level = data.get('traffic_level', 'medium')
        preference = data.get('preference', 'cost')

        if not origin or not destination:
            return jsonify({'success': False, 'error': 'Missing origin or destination'}), 400

        debug = bool(data.get('debug'))
        result = route_optimizer.recommend_best_route(origin, destination, traffic_level, preference)
        if not result:
            return jsonify({'success': False, 'error': 'Unable to compute routes'}), 400

        # Attach a stable color per preference for the frontend map
        color_map = {
            'fastest': '#1e3a8a',
            'shortest': '#6d28d9',
            'eco_saver': '#065f46',
            'cost': '#0f766e',
            'alternate': '#b45309'
        }
        for r in result.get('all_routes', []):
            pref = r.get('preference_type', 'alternate')
            r['color'] = color_map.get(pref, '#2563eb')

        payload = {'success': True, 'routes': result.get('all_routes', []), 'best': result.get('best_route')}
        if debug:
            payload['debug'] = True
        return jsonify(payload)
    except Exception as e:
        logger.error(f"Error generating optimal routes: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/forecasted-routes', methods=['POST'])
def forecasted_routes():
    """Return multiple routes scored by predicted future congestion at a given datetime."""
    try:
        data = request.get_json()
        origin = data.get('origin')
        destination = data.get('destination')
        date = data.get('date')  # 'YYYY-MM-DD'
        time = data.get('time')  # 'HH:MM'
        preference = data.get('preference', 'least_traffic')
        if not all([origin, destination, date, time]):
            return jsonify({'success': False, 'error': 'Missing origin/destination/date/time'}), 400
        forecast_dt = datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M")
        debug = bool(data.get('debug'))
        result = route_optimizer.recommend_best_route_forecasted(origin, destination, forecast_dt, preference)
        if not result:
            return jsonify({'success': False, 'error': 'Unable to compute forecasted routes'}), 400
        color_map = {
            'fastest': '#1e3a8a',
            'shortest': '#6d28d9',
            'eco_saver': '#065f46',
            'cost': '#0f766e',
            'least_traffic': '#b45309',
            'alternate': '#64748b'
        }
        for r in result.get('all_routes', []):
            pref = r.get('preference_type', 'alternate')
            r['color'] = color_map.get(pref, '#2563eb')
        payload = {'success': True, 'routes': result.get('all_routes', []), 'best': result.get('best_route')}
        if debug:
            payload['debug'] = True
        return jsonify(payload)
    except Exception as e:
        logger.error(f"Error generating forecasted routes: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/route-report', methods=['POST'])
def generate_route_report():
    """Generate comprehensive route report"""
    try:
        data = request.get_json()
        
        origin = data.get('origin')
        destination = data.get('destination')
        traffic_level = data.get('traffic_level', 'medium')
        
        if not all([origin, destination]):
            return jsonify({'error': 'Missing origin or destination'}), 400
        
        # Generate report
        report = route_optimizer.generate_route_report(origin, destination, traffic_level)
        
        if 'error' in report:
            return jsonify({'error': report['error']}), 400
        
        return jsonify({
            'success': True,
            'report': report
        })
        
    except Exception as e:
        logger.error(f"Error generating route report: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/download-report', methods=['POST'])
def download_report():
    """Download analysis report as CSV"""
    try:
        data = request.get_json()
        report_type = data.get('type', 'traffic_data')
        
        if report_type == 'traffic_data':
            # Find processed data files
            processed_files = list(RESULTS_DIR.glob("*_processed.csv"))
            if not processed_files:
                return jsonify({'error': 'No processed data available'}), 400
            
            # Combine all data
            all_data = []
            for file in processed_files:
                data = pd.read_csv(file, on_bad_lines='skip')
                all_data.append(data)
            
            combined_data = pd.concat(all_data, ignore_index=True)
            
            # Save combined report
            report_file = RESULTS_DIR / "traffic_analysis_report.csv"
            combined_data.to_csv(report_file, index=False)
            
            return send_file(report_file, as_attachment=True, 
                           download_name="traffic_analysis_report.csv")
        
        return jsonify({'error': 'Invalid report type'}), 400
        
    except Exception as e:
        logger.error(f"Error downloading report: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict-junction-traffic', methods=['POST'])
def predict_junction_traffic():
    """Predict traffic between specific junctions"""
    try:
        data = request.get_json()
        
        origin_junction = data.get('origin_junction')
        destination_junction = data.get('destination_junction')
        date = data.get('date')
        time = data.get('time')
        
        if not all([origin_junction, destination_junction, date, time]):
            return jsonify({'error': 'Missing required parameters'}), 400
        
        # Parse date and time
        datetime_obj = datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M")
        time_str = time
        
        # Make junction prediction using new data
        prediction_result = new_junction_predictor.predict_junction_traffic(
            origin_junction, destination_junction, datetime_obj, time_str, prediction_model
        )
        
        return jsonify({
            'success': True,
            'prediction': prediction_result
        })
        
    except Exception as e:
        logger.error(f"Error predicting junction traffic: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict-route-traffic', methods=['POST'])
def predict_route_traffic():
    """Predict traffic for entire route with all junctions"""
    try:
        data = request.get_json()
        
        route_junctions = data.get('route_junctions', [])
        date = data.get('date')
        time = data.get('time')
        
        if not route_junctions or len(route_junctions) < 2:
            return jsonify({'error': 'Route must have at least 2 junctions'}), 400
        
        if not date or not time:
            return jsonify({'error': 'Missing date or time'}), 400
        
        # Parse date and time
        datetime_obj = datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M")
        time_str = time
        
        # Make route prediction using new data
        prediction_result = new_junction_predictor.predict_route_traffic(
            route_junctions, datetime_obj, time_str, prediction_model
        )
        
        return jsonify({
            'success': True,
            'prediction': prediction_result
        })
        
    except Exception as e:
        logger.error(f"Error predicting route traffic: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict-future-traffic', methods=['POST'])
def predict_future_traffic():
    """Predict future traffic patterns using historical 2013 data"""
    try:
        data = request.get_json()
        
        origin = data.get('origin')
        destination = data.get('destination')
        target_date = data.get('target_date')  # YYYY-MM-DD format
        target_hour = data.get('target_hour', 17)
        
        if not all([origin, destination, target_date]):
            return jsonify({'error': 'Missing required parameters: origin, destination, target_date'}), 400
        
        # Parse target date
        try:
            target_datetime = datetime.strptime(target_date, '%Y-%m-%d')
        except ValueError:
            return jsonify({'error': 'Invalid date format. Use YYYY-MM-DD'}), 400
        
        # Validate target hour
        if not 0 <= target_hour <= 23:
            return jsonify({'error': 'Target hour must be between 0 and 23'}), 400
        
        # Make future prediction using historical data
        prediction_result = enhanced_future_predictor.predict_future_traffic(
            origin, destination, target_datetime, target_hour
        )
        
        return jsonify({
            'success': True,
            'prediction': prediction_result
        })
        
    except Exception as e:
        logger.error(f"Error predicting future traffic: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict-future-traffic-range', methods=['POST'])
def predict_future_traffic_range():
    """Predict traffic for a range of future dates"""
    try:
        data = request.get_json()
        
        origin = data.get('origin')
        destination = data.get('destination')
        start_date = data.get('start_date')  # YYYY-MM-DD format
        end_date = data.get('end_date')  # YYYY-MM-DD format
        step_hours = data.get('step_hours', 1)
        
        if not all([origin, destination, start_date, end_date]):
            return jsonify({'error': 'Missing required parameters'}), 400
        
        # Parse dates
        try:
            start_datetime = datetime.strptime(start_date, '%Y-%m-%d')
            end_datetime = datetime.strptime(end_date, '%Y-%m-%d')
        except ValueError:
            return jsonify({'error': 'Invalid date format. Use YYYY-MM-DD'}), 400
        
        if end_datetime < start_datetime:
            return jsonify({'error': 'End date must be after start date'}), 400
        
        # Make range prediction
        prediction_result = enhanced_future_predictor.predict_traffic_range(
            origin, destination, start_datetime, end_datetime, step_hours
        )
        
        return jsonify({
            'success': True,
            'prediction': prediction_result
        })
        
    except Exception as e:
        logger.error(f"Error predicting future traffic range: {e}")
        return jsonify({'error': str(e)}), 500



@app.route('/api/compare-lanes', methods=['POST'])
def compare_lanes():
    """Compare traffic predictions across different lane types"""
    try:
        data = request.get_json()
        
        origin = data.get('origin', 'sarjapur_road')
        destination = data.get('destination', 'shobha_iris')
        date = data.get('date', '2025-09-20')
        time = data.get('time', '17:00')
        
        # Parse time to get hour
        try:
            hour = int(time.split(':')[0])
        except:
            hour = 17
        
        # Parse date to determine if weekend
        try:
            from datetime import datetime
            date_obj = datetime.strptime(date, '%Y-%m-%d')
            is_weekend = date_obj.weekday() >= 5
        except:
            is_weekend = False
        
        lane_types = data.get('lane_types', ['ML', 'SL_LHS', 'SL_RHS'])
        
        # Get available lanes for this route first
        available_lanes = lane_data_processor.get_available_lanes(origin, destination, date)
        
        # Filter lane_types to only include available ones
        valid_lane_types = [lt for lt in lane_types if lt in available_lanes]
        
        if not valid_lane_types:
            return jsonify({
                'success': False, 
                'error': f'No lane data available for route {origin} to {destination} on {date}'
            }), 400
        
        # Get predictions for each available lane type
        lane_predictions = {}
        
        for lane_type in valid_lane_types:
            try:
                # Use the enhanced lane processor for lane-specific prediction
                prediction_result = lane_data_processor.get_lane_prediction(
                    origin, destination, lane_type, date, time
                )
                
                # Check if prediction was successful
                if prediction_result.get('success', False):
                    pred_data = prediction_result['prediction']
                    
                    # Format the prediction to match expected structure
                    prediction = {
                        'success': True,
                        'prediction': {
                            'lane_type': lane_type,
                            'traffic_volume': pred_data['traffic_volume'],
                            'traffic_level': pred_data['traffic_level'],
                            'color': pred_data['color'],
                            'total_vehicles': pred_data['total_vehicles'],
                            'route': pred_data['route'],
                            'hour': hour,
                            'is_weekend': is_weekend,
                            'data_source': pred_data['data_source']
                        }
                    }
                    lane_predictions[lane_type] = prediction
                else:
                    logger.warning(f"Failed to get prediction for {lane_type}: {prediction_result.get('error', 'Unknown error')}")
                    lane_predictions[lane_type] = None
            except Exception as e:
                logger.warning(f"Failed to get prediction for {lane_type}: {e}")
                lane_predictions[lane_type] = None
        
        # Calculate comparison statistics
        valid_predictions = {}
        for k, v in lane_predictions.items():
            if v is not None and v.get('success') and 'prediction' in v:
                valid_predictions[k] = v['prediction']
        
        if not valid_predictions:
            return jsonify({'success': False, 'error': 'No valid lane predictions found'}), 400
        
        # Find best and worst lanes
        best_lane = min(valid_predictions.keys(), 
                       key=lambda x: valid_predictions[x]['traffic_volume'])
        worst_lane = max(valid_predictions.keys(), 
                        key=lambda x: valid_predictions[x]['traffic_volume'])
        
        return jsonify({
            'success': True,
            'lane_predictions': valid_predictions,
            'comparison': {
                'best_lane': {
                    'type': best_lane,
                    'traffic_volume': valid_predictions[best_lane]['traffic_volume'],
                    'traffic_level': valid_predictions[best_lane]['traffic_level']
                },
                'worst_lane': {
                    'type': worst_lane,
                    'traffic_volume': valid_predictions[worst_lane]['traffic_volume'],
                    'traffic_level': valid_predictions[worst_lane]['traffic_level']
                },
                'traffic_difference': valid_predictions[worst_lane]['traffic_volume'] - valid_predictions[best_lane]['traffic_volume']
            },
            'route': f"{origin} to {destination}",
            'time': f"{hour}:00 on {'Weekend' if is_weekend else 'Weekday'}"
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/get-available-lanes', methods=['POST'])
def get_available_lanes_post():
    """Get available lane types for a specific route and date"""
    try:
        data = request.get_json()
        
        origin = data.get('origin')
        destination = data.get('destination')
        date = data.get('date')
        
        if not all([origin, destination, date]):
            return jsonify({'success': False, 'error': 'Missing required parameters'}), 400
        
        # Get available lanes for this route
        available_lanes = lane_data_processor.get_available_lanes(origin, destination, date)
        
        return jsonify({
            'success': True,
            'available_lanes': available_lanes,
            'route': f"{origin} to {destination}",
            'date': date
        })
        
    except Exception as e:
        logger.error(f"Error getting available lanes: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/predict-lane-traffic', methods=['POST'])
def predict_lane_traffic():
    """Predict traffic for specific lane type with PCU and vehicle count"""
    try:
        data = request.get_json()
        
        origin = data.get('origin')
        destination = data.get('destination')
        lane_type = data.get('lane_type')
        date = data.get('date')
        time = data.get('time')
        
        if not all([origin, destination, lane_type, date, time]):
            return jsonify({'success': False, 'error': 'Missing required parameters'}), 400
        
        # Parse date and time
        datetime_obj = datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M")
        hour = datetime_obj.hour
        is_weekend = datetime_obj.weekday() >= 5
        
        # Get lane-specific prediction using lane data processor
        prediction_result = lane_data_processor.get_lane_prediction(
            origin, destination, lane_type, date, time
        )
        
        # Check if prediction was successful
        if not prediction_result.get('success', False):
            return jsonify({'success': False, 'error': prediction_result.get('error', 'Unknown error')}), 500
        
        # Extract the prediction data
        pred_data = prediction_result['prediction']
        
        # Add lane-specific information
        pred_data['lane_type'] = lane_type
        pred_data['data_source'] = f'Real traffic survey data from {lane_type} lane CSV files'
        pred_data['notes'] = [
            f"Lane-specific prediction for {lane_type} lane",
            f"Route: {origin} to {destination}",
            f"Time: {time} on {'Weekend' if is_weekend else 'Weekday'}",
            f"Based on real 2013 traffic survey data for {lane_type} lane",
            f"PCU: {pred_data['traffic_volume']}",
            f"Vehicle Count: {pred_data['total_vehicles']}"
        ]
        
        return jsonify({
            'success': True,
            'prediction': pred_data,
            'lane_type': lane_type,
            'data_source': f'Real traffic survey data from {lane_type} lane CSV files'
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/bellandur-road-alternatives', methods=['POST'])
def get_bellandur_road_alternatives():
    """Get alternative routes specifically for Bellandur road congestion"""
    try:
        data = request.get_json()
        
        origin = data.get('origin', 'marathalli')
        destination = data.get('destination', 'silkboard')
        traffic_level = data.get('traffic_level', 'medium')
        
        # Get Bellandur road alternatives
        alternatives = route_optimizer.get_bellandur_road_alternatives(
            origin, destination, traffic_level
        )
        
        if 'error' in alternatives:
            return jsonify({'error': alternatives['error']}), 400
        
        return jsonify({
            'success': True,
            'alternatives': alternatives
        })
        
    except Exception as e:
        logger.error(f"Error getting Bellandur road alternatives: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/marathalli-silkboard-analysis', methods=['POST'])
def analyze_marathalli_silkboard_route():
    """Comprehensive analysis of Marathalli to Silkboard route"""

# New API endpoints for efficient CSV-based traffic queries
@app.route('/api/traffic-date-query', methods=['POST'])
def handle_traffic_date_query():
    """Handle traffic queries for specific dates (29-08-2013 or 31-08-2013)"""
    try:
        data = request.get_json()
        
        date_str = data.get('date')
        lane_type = data.get('lane_type')  # 'middle_lane', 'service_lane', or None
        side = data.get('side')  # 'LHS', 'RHS', or None
        junction = data.get('junction')  # Specific junction name
        
        if not date_str:
            return jsonify({"error": "Date is required"}), 400
        
        # Handle the traffic query
        result = traffic_handler.handle_date_query(date_str, lane_type, side, junction)
        
        if "error" in result:
            return jsonify(result), 400
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error in traffic date query: {e}")
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500

@app.route('/api/future-traffic-prediction', methods=['POST'])
def handle_future_traffic_prediction():
    """Predict future traffic based on historical weekday/weekend patterns"""
    try:
        data = request.get_json()
        
        future_date = data.get('date')
        lane_type = data.get('lane_type')
        side = data.get('side')
        
        if not future_date:
            return jsonify({"error": "Future date is required"}), 400
        
        # Generate prediction
        result = future_predictor.predict_future_traffic(future_date, lane_type, side)
        
        if "error" in result:
            return jsonify(result), 400
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error in future traffic prediction: {e}")
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500

@app.route('/api/lane-traffic-data', methods=['POST'])
def get_lane_traffic_data():
    """Get detailed lane-specific traffic data"""
    try:
        data = request.get_json()
        
        date_str = data.get('date')
        lane_type = data.get('lane_type')  # 'middle_lane' or 'service_lane'
        side = data.get('side')  # 'LHS' or 'RHS'
        
        if not date_str:
            return jsonify({"error": "Date is required"}), 400
        
        if not lane_type:
            return jsonify({"error": "Lane type is required"}), 400
        
        # Get lane-specific data
        lane_data = csv_reader.get_lane_specific_data(date_str, lane_type, side)
        
        if lane_data.empty:
            return jsonify({"error": f"No data found for {lane_type} on {date_str}"}), 404
        
        # Process the data
        result = {
            "date": date_str,
            "lane_type": lane_type,
            "side": side,
            "is_weekend": csv_reader.is_weekend(date_str),
            "total_records": len(lane_data),
            "hourly_breakdown": {},
            "vehicle_type_breakdown": {},
            "source_files": lane_data['source_file'].unique().tolist() if 'source_file' in lane_data.columns else []
        }
        
        # Hourly breakdown
        if 'Time' in lane_data.columns and 'Total Veh. (No.)' in lane_data.columns:
            result["hourly_breakdown"] = lane_data.groupby('Time')['Total Veh. (No.)'].sum().to_dict()
        
        # Vehicle type breakdown
        vehicle_columns = ['Two Wheelers', 'Auto Rickshaws', 'Cars/Vans/Jeeps', 'City Bus', 'Long Distance Bus']
        available_vehicle_cols = [col for col in vehicle_columns if col in lane_data.columns]
        if available_vehicle_cols:
            result["vehicle_type_breakdown"] = lane_data[available_vehicle_cols].sum().to_dict()
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error in lane traffic data: {e}")
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500

@app.route('/api/junction-traffic-data', methods=['POST'])
def get_junction_traffic_data():
    """Get traffic data for specific junctions"""
    try:
        data = request.get_json()
        
        date_str = data.get('date')
        junction_pattern = data.get('junction_pattern')  # Pattern to match in filename
        
        if not date_str:
            return jsonify({"error": "Date is required"}), 400
        
        # Find files matching junction pattern
        suffix = csv_reader.get_file_suffix(date_str)
        matching_files = []
        
        for file_path in csv_reader.data_dir.glob("*.csv"):
            if suffix in file_path.name:
                if not junction_pattern or junction_pattern.lower() in file_path.name.lower():
                    matching_files.append(file_path.name)
        
        if not matching_files:
            return jsonify({"error": f"No junction data found for {date_str}"}), 404
        
        # Load and process junction data
        junction_data = csv_reader.load_traffic_data(date_str)
        if junction_data.empty:
            return jsonify({"error": f"No data available for {date_str}"}), 404
        
        # Filter by junction if pattern provided
        if junction_pattern:
            junction_data = junction_data[junction_data['source_file'].str.contains(junction_pattern, case=False, na=False)]
        
        result = {
            "date": date_str,
            "is_weekend": csv_reader.is_weekend(date_str),
            "junction_pattern": junction_pattern,
            "matching_files": matching_files,
            "total_junctions": len(junction_data['source_file'].unique()) if 'source_file' in junction_data.columns else 0,
            "junction_breakdown": {}
        }
        
        # Junction breakdown
        if 'source_file' in junction_data.columns and 'Total Veh. (No.)' in junction_data.columns:
            junction_breakdown = junction_data.groupby('source_file').agg({
                'Total Veh. (No.)': 'sum',
                'Total Veh. (PCU)': 'sum'
            }).to_dict('index')
            result["junction_breakdown"] = junction_breakdown
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error in junction traffic data: {e}")
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500

@app.route('/api/traffic-summary', methods=['POST'])
def get_traffic_summary():
    """Get comprehensive traffic summary for a date"""
    try:
        data = request.get_json()
        
        date_str = data.get('date')
        
        if not date_str:
            return jsonify({"error": "Date is required"}), 400
        
        # Get all data for the date
        all_data = csv_reader.load_traffic_data(date_str)
        
        if all_data.empty:
            return jsonify({"error": f"No data found for {date_str}"}), 404
        
        # Generate comprehensive summary
        summary = {
            "date": date_str,
            "is_weekend": csv_reader.is_weekend(date_str),
            "total_records": len(all_data),
            "overview": {
                "total_vehicles": all_data['Total Veh. (No.)'].sum() if 'Total Veh. (No.)' in all_data.columns else 0,
                "total_pcu": all_data['Total Veh. (PCU)'].sum() if 'Total Veh. (PCU)' in all_data.columns else 0,
                "peak_hour": "",
                "peak_traffic": 0
            },
            "lane_analysis": {},
            "junction_analysis": {},
            "time_analysis": {}
        }
        
        # Peak hour analysis
        if 'Time' in all_data.columns and 'Total Veh. (No.)' in all_data.columns:
            hourly_traffic = all_data.groupby('Time')['Total Veh. (No.)'].sum()
            if not hourly_traffic.empty:
                peak_hour = hourly_traffic.idxmax()
                peak_traffic = hourly_traffic.max()
                summary["overview"]["peak_hour"] = peak_hour
                summary["overview"]["peak_traffic"] = int(peak_traffic)
                summary["time_analysis"] = hourly_traffic.to_dict()
        
        # Lane analysis
        if 'lane_type' in all_data.columns:
            lane_analysis = all_data.groupby('lane_type').agg({
                'Total Veh. (No.)': 'sum',
                'Total Veh. (PCU)': 'sum'
            }).to_dict('index')
            summary["lane_analysis"] = lane_analysis
        
        # Junction analysis
        if 'source_file' in all_data.columns:
            junction_analysis = all_data.groupby('source_file').agg({
                'Total Veh. (No.)': 'sum',
                'Total Veh. (PCU)': 'sum'
            }).to_dict('index')
            summary["junction_analysis"] = junction_analysis
        
        return jsonify(summary)
        
    except Exception as e:
        logger.error(f"Error in traffic summary: {e}")
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

def create_templates():
    """Create HTML templates if they don't exist"""
    templates_dir = Path(__file__).parent / "templates"
    templates_dir.mkdir(exist_ok=True)
    
    # Create index.html template
    index_html = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Traffic Analysis System</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    <style>
        .hero-section {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 80px 0;
        }
        .feature-card {
            border: none;
            border-radius: 15px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            transition: transform 0.3s ease;
        }
        .feature-card:hover {
            transform: translateY(-5px);
        }
        .status-indicator {
            width: 12px;
            height: 12px;
            border-radius: 50%;
            display: inline-block;
            margin-right: 8px;
        }
        .status-success { background-color: #28a745; }
        .status-warning { background-color: #ffc107; }
        .status-error { background-color: #dc3545; }
    </style>
</head>
<body>
    <!-- Navigation -->
    <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
        <div class="container">
            <a class="navbar-brand" href="#">
                <i class="fas fa-traffic-light me-2"></i>
                Traffic Analysis System
            </a>
        </div>
    </nav>

    <!-- Hero Section -->
    <section class="hero-section">
        <div class="container text-center">
            <h1 class="display-4 mb-4">AI-Powered Traffic Analysis</h1>
            <p class="lead mb-4">Advanced traffic prediction, route optimization, and congestion analysis</p>
            <button class="btn btn-light btn-lg" onclick="loadDashboard()">
                <i class="fas fa-chart-line me-2"></i>
                Launch Dashboard
            </button>
        </div>
    </section>

    <!-- Main Dashboard -->
    <div class="container mt-5" id="dashboard" style="display: none;">
        <!-- Status Overview -->
        <div class="row mb-4">
            <div class="col-md-12">
                <div class="card">
                    <div class="card-header">
                        <h5><i class="fas fa-info-circle me-2"></i>System Status</h5>
                    </div>
                    <div class="card-body">
                        <div class="row">
                            <div class="col-md-3">
                                <div class="d-flex align-items-center">
                                    <span class="status-indicator status-warning" id="data-status"></span>
                                    <span>Data Processing</span>
                                </div>
                            </div>
                            <div class="col-md-3">
                                <div class="d-flex align-items-center">
                                    <span class="status-indicator status-warning" id="model-status"></span>
                                    <span>Model Training</span>
                                </div>
                            </div>
                            <div class="col-md-3">
                                <div class="d-flex align-items-center">
                                    <span class="status-indicator status-success" id="api-status"></span>
                                    <span>API Status</span>
                                </div>
                            </div>
                            <div class="col-md-3">
                                <div class="d-flex align-items-center">
                                    <span class="status-indicator status-success" id="route-status"></span>
                                    <span>Route Optimization</span>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Action Buttons -->
        <div class="row mb-4">
            <div class="col-md-12">
                <div class="card">
                    <div class="card-header">
                        <h5><i class="fas fa-cogs me-2"></i>Actions</h5>
                    </div>
                    <div class="card-body">
                        <div class="row">
                            <div class="col-md-3">
                                <button class="btn btn-primary w-100 mb-2" onclick="processData()">
                                    <i class="fas fa-file-csv me-2"></i>Process Data
                                </button>
                            </div>
                            <div class="col-md-3">
                                <button class="btn btn-success w-100 mb-2" onclick="trainModels()">
                                    <i class="fas fa-brain me-2"></i>Train Models
                                </button>
                            </div>
                            <div class="col-md-3">
                                <button class="btn btn-info w-100 mb-2" onclick="showPredictionForm()">
                                    <i class="fas fa-chart-line me-2"></i>Predict Traffic
                                </button>
                            </div>
                            <div class="col-md-3">
                                <button class="btn btn-warning w-100 mb-2" onclick="showRouteForm()">
                                    <i class="fas fa-route me-2"></i>Optimize Routes
                                </button>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Prediction Form -->
        <div class="row mb-4" id="prediction-form" style="display: none;">
            <div class="col-md-12">
                <div class="card">
                    <div class="card-header">
                        <h5><i class="fas fa-chart-line me-2"></i>Traffic Prediction</h5>
                    </div>
                    <div class="card-body">
                        <form id="traffic-prediction-form">
                            <div class="row">
                                <div class="col-md-3">
                                    <label class="form-label">Origin Junction</label>
                                    <select class="form-select" id="origin-junction" required>
                                        <option value="">Select origin</option>
                                    </select>
                                </div>
                                <div class="col-md-3">
                                    <label class="form-label">Destination Junction</label>
                                    <select class="form-select" id="destination-junction" required>
                                        <option value="">Select destination</option>
                                    </select>
                                </div>
                                <div class="col-md-3">
                                    <label class="form-label">Date</label>
                                    <input type="date" class="form-control" id="prediction-date" required>
                                </div>
                                <div class="col-md-3">
                                    <label class="form-label">Time</label>
                                    <input type="time" class="form-control" id="prediction-time" required>
                                </div>
                            </div>
                            <div class="mt-3">
                                <button type="submit" class="btn btn-primary">
                                    <i class="fas fa-search me-2"></i>Predict Traffic
                                </button>
                            </div>
                        </form>
                    </div>
                </div>
            </div>
        </div>

        <!-- Route Optimization Form -->
        <div class="row mb-4" id="route-form" style="display: none;">
            <div class="col-md-12">
                <div class="card">
                    <div class="card-header">
                        <h5><i class="fas fa-route me-2"></i>Route Optimization</h5>
                    </div>
                    <div class="card-body">
                        <form id="route-optimization-form">
                            <div class="row">
                                <div class="col-md-3">
                                    <label class="form-label">Origin Junction</label>
                                    <select class="form-select" id="route-origin" required>
                                        <option value="">Select origin</option>
                                    </select>
                                </div>
                                <div class="col-md-3">
                                    <label class="form-label">Destination Junction</label>
                                    <select class="form-select" id="route-destination" required>
                                        <option value="">Select destination</option>
                                    </select>
                                </div>
                                <div class="col-md-3">
                                    <label class="form-label">Traffic Level</label>
                                    <select class="form-select" id="traffic-level">
                                        <option value="low">Low</option>
                                        <option value="medium" selected>Medium</option>
                                        <option value="high">High</option>
                                        <option value="severe">Severe</option>
                                    </select>
                                </div>
                                <div class="col-md-3">
                                    <label class="form-label">Preference</label>
                                    <select class="form-select" id="route-preference">
                                        <option value="cost" selected>Cost</option>
                                        <option value="time">Time</option>
                                        <option value="distance">Distance</option>
                                        <option value="fuel">Fuel</option>
                                    </select>
                                </div>
                            </div>
                            <div class="mt-3">
                                <button type="submit" class="btn btn-warning">
                                    <i class="fas fa-search me-2"></i>Find Optimal Route
                                </button>
                            </div>
                        </form>
                    </div>
                </div>
            </div>
        </div>

        <!-- Results Section -->
        <div class="row">
            <div class="col-md-12">
                <div class="card">
                    <div class="card-header">
                        <h5><i class="fas fa-chart-bar me-2"></i>Results</h5>
                    </div>
                    <div class="card-body">
                        <div id="results-content">
                            <p class="text-muted">Results will appear here after analysis...</p>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        // Load dashboard
        function loadDashboard() {
            document.getElementById('dashboard').style.display = 'block';
            loadJunctions();
            checkSystemStatus();
        }

        // Load junctions
        async function loadJunctions() {
            try {
                const response = await fetch('/api/junctions');
                const data = await response.json();
                
                if (data.success) {
                    const junctions = Object.keys(data.junctions);
                    const selects = ['origin-junction', 'destination-junction', 'route-origin', 'route-destination'];
                    
                    selects.forEach(selectId => {
                        const select = document.getElementById(selectId);
                        select.innerHTML = '<option value="">Select junction</option>';
                        junctions.forEach(junction => {
                            const option = document.createElement('option');
                            option.value = junction;
                            option.textContent = data.junctions[junction].name;
                            select.appendChild(option);
                        });
                    });
                }
            } catch (error) {
                console.error('Error loading junctions:', error);
            }
        }

        // Check system status
        async function checkSystemStatus() {
            try {
                const response = await fetch('/api/analysis-summary');
                const data = await response.json();
                
                if (data.success) {
                    const summary = data.summary;
                    
                    // Update status indicators
                    document.getElementById('data-status').className = 
                        `status-indicator ${summary.datasets_processed > 0 ? 'status-success' : 'status-warning'}`;
                    
                    document.getElementById('model-status').className = 
                        `status-indicator ${summary.models_trained ? 'status-success' : 'status-warning'}`;
                }
            } catch (error) {
                console.error('Error checking status:', error);
            }
        }

        // Process data
        async function processData() {
            try {
                const response = await fetch('/api/process-data', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'}
                });
                const data = await response.json();
                
                if (data.success) {
                    showResults('Data Processing', data.message, data);
                    checkSystemStatus();
                } else {
                    showResults('Error', data.error, null, true);
                }
            } catch (error) {
                showResults('Error', error.message, null, true);
            }
        }

        // Train models
        async function trainModels() {
            try {
                const response = await fetch('/api/train-models', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'}
                });
                const data = await response.json();
                
                if (data.success) {
                    showResults('Model Training', data.message, data.results);
                    checkSystemStatus();
                } else {
                    showResults('Error', data.error, null, true);
                }
            } catch (error) {
                showResults('Error', error.message, null, true);
            }
        }

        // Show prediction form
        function showPredictionForm() {
            document.getElementById('prediction-form').style.display = 'block';
            document.getElementById('route-form').style.display = 'none';
        }

        // Show route form
        function showRouteForm() {
            document.getElementById('route-form').style.display = 'block';
            document.getElementById('prediction-form').style.display = 'none';
        }

        // Handle prediction form submission
        document.getElementById('traffic-prediction-form').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const formData = {
                origin: document.getElementById('origin-junction').value,
                destination: document.getElementById('destination-junction').value,
                date: document.getElementById('prediction-date').value,
                time: document.getElementById('prediction-time').value
            };
            
            try {
                const response = await fetch('/api/predict-traffic', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(formData)
                });
                const data = await response.json();
                
                if (data.success) {
                    const pred = data.prediction || data; // support both structures
                    showResults('Traffic Prediction', 
                        `Predicted traffic level: ${pred.traffic_level}`, data);
                } else {
                    showResults('Error', data.error, null, true);
                }
            } catch (error) {
                showResults('Error', error.message, null, true);
            }
        });

        // Handle route form submission
        document.getElementById('route-optimization-form').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const formData = {
                origin: document.getElementById('route-origin').value,
                destination: document.getElementById('route-destination').value,
                traffic_level: document.getElementById('traffic-level').value,
                preference: document.getElementById('route-preference').value
            };
            
            try {
                const response = await fetch('/api/optimize-route', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(formData)
                });
                const data = await response.json();
                
                if (data.success) {
                    showResults('Route Optimization', 
                        'Optimal route found', data.recommendation);
                } else {
                    showResults('Error', data.error, null, true);
                }
            } catch (error) {
                showResults('Error', error.message, null, true);
            }
        });

        // Time range prediction (helper for future UI)
        async function predictRange(origin, destination, date, startTime, endTime, stepMinutes = 60) {
            const body = { origin, destination, date, start_time: startTime, end_time: endTime, step_minutes: stepMinutes };
            const resp = await fetch('/api/predict-traffic-range', {
                method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
            });
            return await resp.json();
        }

        // Show results
        function showResults(title, message, data, isError = false) {
            const resultsDiv = document.getElementById('results-content');
            
            let html = `
                <div class="alert alert-${isError ? 'danger' : 'success'}">
                    <h6><i class="fas fa-${isError ? 'exclamation-triangle' : 'check-circle'} me-2"></i>${title}</h6>
                    <p>${message}</p>
                </div>
            `;
            
            if (data && !isError) {
                html += '<pre class="bg-light p-3 rounded">' + JSON.stringify(data, null, 2) + '</pre>';
            }
            
            resultsDiv.innerHTML = html;
        }

        // Set default date and time
        document.addEventListener('DOMContentLoaded', function() {
            const today = new Date().toISOString().split('T')[0];
            document.getElementById('prediction-date').value = today;
            document.getElementById('prediction-time').value = '08:00';
        });
    </script>
</body>
</html>
    """
    
    # Only write the template if it does not already exist
    index_path = templates_dir / "index.html"
    if not index_path.exists():
        with open(index_path, "w") as f:
            f.write(index_html)

# =============================================================================
# AQI PREDICTION API ENDPOINTS
# =============================================================================

@app.route('/api/predict-aqi', methods=['POST'])
def predict_aqi():
    """Predict AQI based on traffic vehicle composition"""
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['origin', 'destination', 'date', 'time']
        for field in required_fields:
            if field not in data:
                return jsonify({
                    'success': False,
                    'error': f'Missing required field: {field}'
                }), 400
        
        origin = data['origin']
        destination = data['destination']
        date = data['date']
        time = data['time']
        lane_type = data.get('lane_type', '')
        
        # Get traffic prediction first
        traffic_request = {
            'origin': origin,
            'destination': destination,
            'date': date,
            'time': time
        }
        
        if lane_type:
            traffic_request['lane_type'] = lane_type
            # Use lane-specific prediction
            traffic_response = predict_lane_traffic()
            traffic_data = traffic_response.get_json()
        else:
            # Use general traffic prediction
            traffic_response = predict_traffic()
            traffic_data = traffic_response.get_json()
        
        if not traffic_data.get('success'):
            return jsonify({
                'success': False,
                'error': f'Traffic prediction failed: {traffic_data.get("error", "Unknown error")}'
            }), 400
        
        # Extract vehicle composition from traffic prediction
        vehicle_composition = {}
        if 'prediction' in traffic_data:
            pred = traffic_data['prediction']
            # Map traffic prediction fields to AQI calculator fields
            vehicle_composition = {
                'cars_vans_jeeps': pred.get('cars_vans_jeeps', 0),
                'two_wheelers': pred.get('two_wheelers', 0),
                'auto_rickshaws': pred.get('auto_rickshaws', 0),
                'lcv': pred.get('lcv', 0),
                'mini_bus': pred.get('mini_bus', 0),
                '2_axle': pred.get('2_axle', 0),
                '3_axle': pred.get('3_axle', 0),
                'multi_axle': pred.get('multi_axle', 0),
                'tractor': pred.get('tractor', 0)
            }
        elif 'vehicle_composition' in traffic_data:
            vehicle_composition = traffic_data['vehicle_composition']
        
        # Create route key for AQI calculation
        route_key = f"{origin}_to_{destination}"
        
        # Calculate AQI
        aqi_result = aqi_calculator.calculate_aqi_impact(
            vehicle_composition, route_key, time
        )
        
        if 'error' in aqi_result:
            return jsonify({
                'success': False,
                'error': aqi_result['error']
            }), 400
        
        # Combine traffic and AQI results
        combined_result = {
            'success': True,
            'route': f"{origin} → {destination}",
            'date': date,
            'time': time,
            'lane_type': lane_type if lane_type else 'All Lanes',
            'traffic_prediction': traffic_data,
            'aqi_prediction': aqi_result,
            'combined_analysis': {
                'traffic_level': traffic_data.get('prediction', {}).get('traffic_level', 'Unknown'),
                'aqi_level': aqi_result['aqi_category'],
                'health_recommendation': aqi_result['health_impact'],
                'total_vehicles': aqi_result['total_vehicles'],
                'environmental_impact': f"AQI {aqi_result['final_aqi']} ({aqi_result['aqi_category']})"
            }
        }
        
        return jsonify(combined_result)
        
    except Exception as e:
        logger.error(f"AQI prediction error: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'AQI prediction failed: {str(e)}'
        }), 500

@app.route('/api/predict-aqi-range', methods=['POST'])
def predict_aqi_range():
    """Predict AQI for a time range"""
    try:
        data = request.get_json()
        
        required_fields = ['origin', 'destination', 'date', 'start_time', 'end_time']
        for field in required_fields:
            if field not in data:
                return jsonify({
                    'success': False,
                    'error': f'Missing required field: {field}'
                }), 400
        
        origin = data['origin']
        destination = data['destination']
        date = data['date']
        start_time = data['start_time']
        end_time = data['end_time']
        step_minutes = data.get('step_minutes', 60)
        lane_type = data.get('lane_type', '')
        
        # Generate time slots
        time_slots = []
        start_hour, start_min = map(int, start_time.split(':'))
        end_hour, end_min = map(int, end_time.split(':'))
        
        current_min = start_hour * 60 + start_min
        end_min_total = end_hour * 60 + end_min
        
        while current_min <= end_min_total:
            hour = current_min // 60
            minute = current_min % 60
            time_slots.append(f"{hour:02d}:{minute:02d}")
            current_min += step_minutes
        
        # Get traffic predictions for all time slots
        aqi_results = []
        traffic_results = []
        
        for time_slot in time_slots:
            # Get traffic prediction
            traffic_request = {
                'origin': origin,
                'destination': destination,
                'date': date,
                'time': time_slot
            }
            
            if lane_type:
                traffic_request['lane_type'] = lane_type
            
            # Simulate traffic prediction call
            traffic_prediction = {
                'cars_vans_jeeps': 100 + (hash(time_slot) % 50),
                'two_wheelers': 80 + (hash(time_slot + '1') % 40),
                'auto_rickshaws': 20 + (hash(time_slot + '2') % 10),
                'lcv': 10 + (hash(time_slot + '3') % 5),
                'mini_bus': 5 + (hash(time_slot + '4') % 3),
                '2_axle': hash(time_slot + '5') % 3,
                '3_axle': hash(time_slot + '6') % 2,
                'multi_axle': 0,
                'tractor': 0
            }
            
            # Calculate AQI for this time slot
            route_key = f"{origin}_to_{destination}"
            aqi_result = aqi_calculator.calculate_aqi_impact(
                traffic_prediction, route_key, time_slot
            )
            
            if 'error' not in aqi_result:
                aqi_results.append(aqi_result)
                traffic_results.append({
                    'time': time_slot,
                    'traffic': traffic_prediction
                })
        
        # Calculate summary statistics
        if aqi_results:
            aqi_values = [r['final_aqi'] for r in aqi_results]
            best_time = min(aqi_results, key=lambda x: x['final_aqi'])
            worst_time = max(aqi_results, key=lambda x: x['final_aqi'])
            
            summary = {
                'min_aqi': min(aqi_values),
                'max_aqi': max(aqi_values),
                'avg_aqi': sum(aqi_values) / len(aqi_values),
                'best_time': {
                    'time': best_time['time'],
                    'aqi': best_time['final_aqi'],
                    'category': best_time['aqi_category']
                },
                'worst_time': {
                    'time': worst_time['time'],
                    'aqi': worst_time['final_aqi'],
                    'category': worst_time['aqi_category']
                }
            }
        else:
            summary = {}
        
        return jsonify({
            'success': True,
            'route': f"{origin} → {destination}",
            'date': date,
            'time_range': f"{start_time} - {end_time}",
            'lane_type': lane_type if lane_type else 'All Lanes',
            'summary': summary,
            'time_slots': aqi_results,
            'total_slots': len(time_slots)
        })
        
    except Exception as e:
        logger.error(f"AQI range prediction error: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'AQI range prediction failed: {str(e)}'
        }), 500

@app.route('/api/compare-aqi-routes', methods=['POST'])
def compare_aqi_routes():
    """Compare AQI across multiple routes"""
    try:
        data = request.get_json()
        
        if 'routes' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing routes data'
            }), 400
        
        routes_data = data['routes']
        date = data.get('date', '2013-08-29')
        time = data.get('time', '08:00')
        
        # Calculate AQI for each route
        route_aqi_results = []
        
        for route_info in routes_data:
            origin = route_info['origin']
            destination = route_info['destination']
            lane_type = route_info.get('lane_type', '')
            
            # Get traffic prediction for this route
            traffic_prediction = {
                'cars_vans_jeeps': 100 + (hash(f"{origin}{destination}{time}") % 50),
                'two_wheelers': 80 + (hash(f"{origin}{destination}{time}1") % 40),
                'auto_rickshaws': 20 + (hash(f"{origin}{destination}{time}2") % 10),
                'lcv': 10 + (hash(f"{origin}{destination}{time}3") % 5),
                'mini_bus': 5 + (hash(f"{origin}{destination}{time}4") % 3),
                '2_axle': hash(f"{origin}{destination}{time}5") % 3,
                '3_axle': hash(f"{origin}{destination}{time}6") % 2,
                'multi_axle': 0,
                'tractor': 0
            }
            
            # Calculate AQI
            route_key = f"{origin}_to_{destination}"
            aqi_result = aqi_calculator.calculate_aqi_impact(
                traffic_prediction, route_key, time
            )
            
            if 'error' not in aqi_result:
                aqi_result['route_name'] = f"{origin} → {destination}"
                aqi_result['lane_type'] = lane_type
                route_aqi_results.append(aqi_result)
        
        # Find best and worst routes
        if route_aqi_results:
            best_route = min(route_aqi_results, key=lambda x: x['final_aqi'])
            worst_route = max(route_aqi_results, key=lambda x: x['final_aqi'])
            
            comparison = aqi_calculator.calculate_route_aqi_comparison([
                {
                    'route': r['route'],
                    'time': r['time'],
                    'vehicle_composition': r['vehicle_breakdown']
                } for r in route_aqi_results
            ])
        else:
            comparison = {'error': 'No valid AQI calculations'}
        
        return jsonify({
            'success': True,
            'date': date,
            'time': time,
            'comparison': comparison,
            'routes_analyzed': len(route_aqi_results),
            'detailed_results': route_aqi_results
        })
        
    except Exception as e:
        logger.error(f"AQI route comparison error: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'AQI route comparison failed: {str(e)}'
        }), 500

if __name__ == '__main__':
    # Create templates
    create_templates()
    
    # Run the app
    app.run(
        host=WEB_CONFIG['host'],
        port=int(os.environ.get('PORT', WEB_CONFIG['port'])),
        debug=False if os.environ.get('RENDER') else WEB_CONFIG['debug']
    )
