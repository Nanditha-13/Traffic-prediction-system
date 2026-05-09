"""
Future Traffic Prediction System
Uses historical CSV data to predict actual future traffic values
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import xgboost as xgb
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import StandardScaler
import pickle
import os
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class FutureTrafficPredictor:
    """Predicts actual future traffic values using historical CSV data"""
    
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.models = {}
        self.scalers = {}
        self.route_patterns = {}
        self.is_trained = False
        
        # Load and process historical data
        self.load_historical_data()
        self.train_models()
    
    def load_historical_data(self):
        """Load and process all historical CSV data"""
        logger.info("Loading historical CSV data for future prediction...")
        
        all_data = []
        csv_files = list(self.data_dir.glob("*.csv"))
        
        for file_path in csv_files:
            try:
                # Use flexible CSV reading to handle inconsistent field counts
                df = pd.read_csv(file_path, on_bad_lines='skip', encoding='utf-8')
                
                # Skip if no data or too few columns
                if df.empty or len(df.columns) < 10:
                    logger.warning(f"Skipping {file_path.name}: insufficient data")
                    continue
                    
                processed_data = self.process_csv_for_training(df, file_path.name)
                if processed_data is not None and not processed_data.empty:
                    all_data.append(processed_data)
                    logger.info(f"Successfully processed {file_path.name}: {len(processed_data)} records")
            except Exception as e:
                logger.warning(f"Failed to process {file_path.name}: {e}")
        
        if all_data:
            self.historical_data = pd.concat(all_data, ignore_index=True)
            logger.info(f"Loaded {len(self.historical_data)} historical records")
            self.calculate_route_patterns()
        else:
            logger.error("No historical data found")
            self.historical_data = pd.DataFrame()
    
    def process_csv_for_training(self, df, filename):
        """Process CSV file for training future prediction models"""
        try:
            # Extract route info from filename
            route_info = self.extract_route_from_filename(filename)
            
            # Process time column
            if 'Time' not in df.columns:
                return None
            
            # Extract hour from time range
            hour_match = df['Time'].str.extract(r'(\d+):')
            if hour_match.empty or hour_match[0].isna().all():
                return None
            
            df['hour'] = pd.to_numeric(hour_match[0], errors='coerce').fillna(8).astype(int)
            
            # Determine if weekday or weekend
            is_weekend = '31' in filename
            
            # Create training features
            training_data = pd.DataFrame({
                'hour': df['hour'],
                'is_weekend': is_weekend,
                'day_of_week': 5 if is_weekend else 2,  # Saturday or Wednesday
                'route': route_info['route'],
                'lane_type': route_info['lane_type'],
                'year': 2013,  # Historical year
                'month': 8,    # August
                'day': 29 if not is_weekend else 31
            })
            
            # Add vehicle composition features
            vehicle_columns = [
                'Two Wheelers', 'Auto Rickshaws', 'Cars/Vans/    Jeeps',
                'City Bus  ', 'Long Distance Bus', 'Institutional/Company Bus',
                'Mini Bus', 'LCV', '2 Axle', '3 Axle', 'Multi Axle', 'Tractor'
            ]
            
            for col in vehicle_columns:
                if col in df.columns:
                    clean_col = col.lower().replace('/', '_').replace(' ', '_').strip('_')
                    training_data[f'vehicle_{clean_col}'] = pd.to_numeric(df[col], errors='coerce').fillna(0)
                else:
                    training_data[f'vehicle_{clean_col}'] = 0
            
            # Add target variables
            if 'Total Veh. (PCU)' in df.columns:
                training_data['target_pcu'] = pd.to_numeric(df['Total Veh. (PCU)'], errors='coerce').fillna(0)
            else:
                training_data['target_pcu'] = 0
            
            if 'Total Veh. (No.)' in df.columns:
                training_data['target_vehicles'] = pd.to_numeric(df['Total Veh. (No.)'], errors='coerce').fillna(0)
            else:
                training_data['target_vehicles'] = 0
            
            # Remove invalid data
            training_data = training_data[training_data['target_pcu'] > 0]
            
            return training_data
            
        except Exception as e:
            logger.error(f"Error processing {filename}: {e}")
            return None
    
    def extract_route_from_filename(self, filename):
        """Extract route information from filename"""
        filename_upper = filename.upper()
        
        # Determine lane type
        lane_type = 'ML'  # Default
        if 'SL' in filename_upper:
            if 'RHS' in filename_upper:
                lane_type = 'SL_RHS'
            elif 'LHS' in filename_upper:
                lane_type = 'SL_LHS'
            else:
                lane_type = 'SL'
        elif 'RHS' in filename_upper:
            lane_type = 'RHS'
        elif 'LHS' in filename_upper:
            lane_type = 'LHS'
        
        # Extract junctions
        junctions = {
            'BELLANDUR': 'bellandur',
            'MARATHAHALLI': 'marthahalli',
            'MARTHAHALLI': 'marthahalli',
            'INTEL': 'intel',
            'SHOBHA': 'shobha',
            'DEVARABISAHALLI': 'devarabisahalli'
        }
        
        clean_name = filename_upper.replace('(', '').replace(')', '').replace('_', ' ')
        junction_positions = {}
        
        for junction_key, junction_value in junctions.items():
            if junction_key in clean_name:
                junction_positions[junction_value] = clean_name.find(junction_key)
        
        if len(junction_positions) >= 2:
            sorted_junctions = sorted(junction_positions.items(), key=lambda x: x[1])
            origin = sorted_junctions[0][0]
            destination = sorted_junctions[1][0]
            route = f"{origin}_to_{destination}"
        else:
            route = "unknown_route"
        
        return {
            'route': route,
            'lane_type': lane_type
        }
    
    def calculate_route_patterns(self):
        """Calculate traffic patterns for each route"""
        logger.info("Calculating route patterns...")
        
        for route in self.historical_data['route'].unique():
            route_data = self.historical_data[self.historical_data['route'] == route]
            
            # Calculate hourly patterns
            hourly_patterns = {}
            for hour in range(24):
                hour_data = route_data[route_data['hour'] == hour]
                if not hour_data.empty:
                    hourly_patterns[hour] = {
                        'avg_pcu': hour_data['target_pcu'].mean(),
                        'max_pcu': hour_data['target_pcu'].max(),
                        'min_pcu': hour_data['target_pcu'].min(),
                        'std_pcu': hour_data['target_pcu'].std()
                    }
            
            # Calculate growth trends (if multiple years available)
            growth_rate = self.calculate_growth_rate(route_data)
            
            self.route_patterns[route] = {
                'hourly_patterns': hourly_patterns,
                'growth_rate': growth_rate,
                'base_year': 2013,
                'avg_daily_pcu': route_data['target_pcu'].mean()
            }
    
    def calculate_growth_rate(self, route_data):
        """Calculate traffic growth rate based on historical patterns"""
        # For now, use a realistic growth rate based on urban traffic patterns
        # In a real system, this would be calculated from multi-year data
        return 0.05  # 5% annual growth rate (realistic for urban areas)
    
    def train_models(self):
        """Train prediction models for each route"""
        if self.historical_data.empty:
            logger.error("No data available for training")
            return
        
        logger.info("Training prediction models...")
        
        for route in self.historical_data['route'].unique():
            try:
                route_data = self.historical_data[self.historical_data['route'] == route]
                
                # Prepare features
                feature_columns = [
                    'hour', 'is_weekend', 'day_of_week', 'year', 'month', 'day'
                ]
                
                # Add vehicle composition features
                vehicle_features = [col for col in route_data.columns if col.startswith('vehicle_')]
                feature_columns.extend(vehicle_features)
                
                X = route_data[feature_columns].fillna(0)
                y = route_data['target_pcu'].values
                
                if len(X) < 10:  # Need minimum data for training
                    logger.warning(f"Insufficient data for route {route}")
                    continue
                
                # Scale features
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
                
                # Train XGBoost model
                model = xgb.XGBRegressor(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42
                )
                
                model.fit(X_scaled, y)
                
                # Store model and scaler
                self.models[route] = model
                self.scalers[route] = scaler
                
                logger.info(f"Trained model for route {route}")
                
            except Exception as e:
                logger.error(f"Error training model for {route}: {e}")
        
        self.is_trained = len(self.models) > 0
        logger.info(f"Training complete. {len(self.models)} models trained.")
    
    def predict_future_traffic(self, origin, destination, future_date, hour, lane_type='ML'):
        """Predict actual future traffic values"""
        try:
            # Parse future date
            if isinstance(future_date, str):
                future_date = datetime.strptime(future_date, '%Y-%m-%d')
            
            # Map origin/destination to route
            route = f"{origin}_to_{destination}"
            
            # Check if we have a trained model for this route
            if route not in self.models:
                # Fallback to pattern-based prediction
                return self.predict_using_patterns(origin, destination, future_date, hour, lane_type)
            
            # Prepare features for prediction
            features = self.create_prediction_features(origin, destination, future_date, hour, lane_type)
            
            # Scale features
            X_scaled = self.scalers[route].transform([features])
            
            # Get prediction
            predicted_pcu = self.models[route].predict(X_scaled)[0]
            
            # Apply growth factor for future years
            years_ahead = future_date.year - 2013
            growth_factor = (1 + self.route_patterns.get(route, {}).get('growth_rate', 0.05)) ** years_ahead
            
            # Apply seasonal and time-of-day adjustments
            time_multiplier = self.get_time_multiplier(hour, future_date.weekday() >= 5)
            
            # Final prediction
            final_prediction = predicted_pcu * growth_factor * time_multiplier
            
            # Add some realistic variation
            variation = np.random.uniform(0.9, 1.1)
            final_prediction *= variation
            
            # Determine traffic level
            traffic_level, color = self.get_traffic_level(final_prediction, future_date.weekday() >= 5)
            
            return {
                'traffic_volume': round(final_prediction, 2),
                'traffic_level': traffic_level,
                'color': color,
                'route': f"{origin} to {destination}",
                'date': future_date.strftime('%Y-%m-%d'),
                'hour': hour,
                'lane_type': lane_type,
                'prediction_method': 'XGBoost ML Model',
                'base_prediction': round(predicted_pcu, 2),
                'growth_factor': round(growth_factor, 3),
                'time_multiplier': round(time_multiplier, 2),
                'years_ahead': years_ahead
            }
            
        except Exception as e:
            logger.error(f"Error in prediction: {e}")
            return None
    
    def predict_using_patterns(self, origin, destination, future_date, hour, lane_type):
        """Fallback prediction using historical patterns"""
        route = f"{origin}_to_{destination}"
        
        if route not in self.route_patterns:
            # Use generic patterns
            base_pcu = 100  # Default base
        else:
            pattern = self.route_patterns[route]
            if hour in pattern['hourly_patterns']:
                base_pcu = pattern['hourly_patterns'][hour]['avg_pcu']
            else:
                base_pcu = pattern['avg_daily_pcu']
        
        # Apply growth and time adjustments
        years_ahead = future_date.year - 2013
        growth_factor = (1 + 0.05) ** years_ahead
        time_multiplier = self.get_time_multiplier(hour, future_date.weekday() >= 5)
        
        final_prediction = base_pcu * growth_factor * time_multiplier
        traffic_level, color = self.get_traffic_level(final_prediction, future_date.weekday() >= 5)
        
        return {
            'traffic_volume': round(final_prediction, 2),
            'traffic_level': traffic_level,
            'color': color,
            'route': f"{origin} to {destination}",
            'date': future_date.strftime('%Y-%m-%d'),
            'hour': hour,
            'lane_type': lane_type,
            'prediction_method': 'Pattern-Based Prediction',
            'base_pcu': round(base_pcu, 2),
            'growth_factor': round(growth_factor, 3),
            'time_multiplier': round(time_multiplier, 2),
            'years_ahead': years_ahead
        }
    
    def create_prediction_features(self, origin, destination, future_date, hour, lane_type):
        """Create feature vector for prediction"""
        # Get historical vehicle composition for this route
        route = f"{origin}_to_{destination}"
        route_data = self.historical_data[self.historical_data['route'] == route]
        
        # Create base features
        features = [
            hour,  # hour
            int(future_date.weekday() >= 5),  # is_weekend
            future_date.weekday(),  # day_of_week
            future_date.year,  # year
            future_date.month,  # month
            future_date.day  # day
        ]
        
        # Add vehicle composition (use historical averages)
        vehicle_features = [col for col in route_data.columns if col.startswith('vehicle_')]
        for feature in vehicle_features:
            if not route_data.empty:
                avg_value = route_data[feature].mean()
                features.append(avg_value)
            else:
                features.append(0)  # Default value
        
        return features
    
    def get_time_multiplier(self, hour, is_weekend):
        """Get time-of-day multiplier for traffic prediction"""
        if is_weekend:
            # Weekend patterns
            if 9 <= hour <= 11:  # Morning activity
                return 1.5
            elif 14 <= hour <= 20:  # Afternoon/evening
                return 2.0
            elif 22 <= hour or hour <= 6:  # Night
                return 0.3
            else:
                return 1.0
        else:
            # Weekday patterns
            if 7 <= hour <= 9:  # Morning rush
                return 2.5
            elif 17 <= hour <= 19:  # Evening rush
                return 3.0
            elif 22 <= hour or hour <= 5:  # Night
                return 0.2
            elif 10 <= hour <= 16:  # Daytime
                return 1.2
            else:
                return 0.8
    
    def get_traffic_level(self, pcu, is_weekend):
        """Determine traffic level based on PCU"""
        if is_weekend:
            # Weekend thresholds (generally higher)
            if pcu < 200:
                return "Low", "green"
            elif pcu < 400:
                return "Medium", "yellow"
            elif pcu < 600:
                return "High", "orange"
            else:
                return "Severe", "red"
        else:
            # Weekday thresholds
            if pcu < 100:
                return "Low", "green"
            elif pcu < 200:
                return "Medium", "yellow"
            elif pcu < 300:
                return "High", "orange"
            else:
                return "Severe", "red"
    
    def save_models(self, model_dir="models"):
        """Save trained models"""
        model_path = Path(model_dir)
        model_path.mkdir(exist_ok=True)
        
        for route, model in self.models.items():
            model.save_model(model_path / f"xgboost_{route}.json")
        
        for route, scaler in self.scalers.items():
            with open(model_path / f"scaler_{route}.pkl", 'wb') as f:
                pickle.dump(scaler, f)
        
        with open(model_path / "route_patterns.pkl", 'wb') as f:
            pickle.dump(self.route_patterns, f)
        
        logger.info("Models saved successfully")
    
    def load_models(self, model_dir="models"):
        """Load pre-trained models"""
        model_path = Path(model_dir)
        
        try:
            # Load route patterns
            if (model_path / "route_patterns.pkl").exists():
                with open(model_path / "route_patterns.pkl", 'rb') as f:
                    self.route_patterns = pickle.load(f)
            
            # Load models and scalers
            for route_pattern_file in model_path.glob("route_patterns.pkl"):
                continue  # Already loaded
            
            for model_file in model_path.glob("xgboost_*.json"):
                route = model_file.stem.replace("xgboost_", "")
                model = xgb.XGBRegressor()
                model.load_model(model_file)
                self.models[route] = model
            
            for scaler_file in model_path.glob("scaler_*.pkl"):
                route = scaler_file.stem.replace("scaler_", "")
                with open(scaler_file, 'rb') as f:
                    scaler = pickle.load(f)
                self.scalers[route] = scaler
            
            self.is_trained = len(self.models) > 0
            logger.info(f"Loaded {len(self.models)} models successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            return False

# Test the future predictor
if __name__ == "__main__":
    print("=== Testing Future Traffic Predictor ===")
    
    # Initialize predictor
    predictor = FutureTrafficPredictor()
    
    # Test predictions for different future dates
    test_cases = [
        ("bellandur", "devarabisahalli", "2024-06-15", 8, "ML"),
        ("marthahalli", "intel", "2025-01-20", 17, "ML"),
        ("bellandur", "shobha", "2026-12-25", 10, "SL"),
    ]
    
    for origin, destination, date, hour, lane_type in test_cases:
        print(f"\n--- Predicting: {origin} to {destination} on {date} at {hour}:00 ---")
        
        result = predictor.predict_future_traffic(origin, destination, date, hour, lane_type)
        
        if result:
            print(f"Predicted Traffic: {result['traffic_volume']} PCU")
            print(f"Traffic Level: {result['traffic_level']}")
            print(f"Method: {result['prediction_method']}")
            print(f"Years Ahead: {result['years_ahead']}")
            print(f"Growth Factor: {result['growth_factor']}")
            print(f"Time Multiplier: {result['time_multiplier']}")
        else:
            print("Prediction failed")
    
    print("\n=== Prediction Complete ===")
