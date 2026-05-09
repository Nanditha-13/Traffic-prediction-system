"""
Advanced Traffic Prediction System using XGBoost + SARIMA Hybrid Model
Optimized for CSV traffic data with vehicle composition and time patterns
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import xgboost as xgb
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pickle
import os
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class AdvancedTrafficPredictor:
    """Advanced traffic prediction using XGBoost + SARIMA hybrid approach"""
    
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.xgb_model = None
        self.sarima_model = None
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.is_trained = False
        
        # Load and preprocess data
        self.load_and_preprocess_data()
    
    def load_and_preprocess_data(self):
        """Load all CSV files and create training dataset"""
        logger.info("Loading and preprocessing traffic data...")
        
        all_data = []
        csv_files = list(self.data_dir.glob("*.csv"))
        
        for file_path in csv_files:
            try:
                df = pd.read_csv(file_path)
                processed_df = self.process_single_csv(df, file_path.name)
                if processed_df is not None and not processed_df.empty:
                    all_data.append(processed_df)
            except Exception as e:
                logger.warning(f"Failed to process {file_path.name}: {e}")
        
        if all_data:
            self.training_data = pd.concat(all_data, ignore_index=True)
            logger.info(f"Loaded {len(self.training_data)} records from {len(all_data)} CSV files")
            self.prepare_features()
        else:
            logger.error("No valid CSV data found")
            self.training_data = pd.DataFrame()
    
    def process_single_csv(self, df, filename):
        """Process a single CSV file into ML-ready format"""
        try:
            # Extract route and date info from filename
            route_info = self.extract_route_info(filename)
            
            # Process time column
            df = df.copy()
            if 'Time' not in df.columns:
                return None
            
            # Extract hour from time range (e.g., "8:00-9:00" -> 8)
            hour_match = df['Time'].str.extract(r'(\d+):')
            if hour_match.empty or hour_match[0].isna().all():
                return None
            
            df['hour'] = pd.to_numeric(hour_match[0], errors='coerce').fillna(8).astype(int)
            
            # Determine if weekday or weekend from filename
            is_weekend = '31' in filename  # 31st = weekend, 29th = weekday
            
            # Create processed dataframe
            processed_df = pd.DataFrame({
                'hour': df['hour'],
                'is_weekend': is_weekend,
                'day_of_week': 5 if is_weekend else 2,  # Saturday or Wednesday
                'route': route_info['route'],
                'lane_type': route_info['lane_type'],
                'direction': route_info['direction']
            })
            
            # Add vehicle type columns
            vehicle_columns = [
                'Two Wheelers', 'Auto Rickshaws', 'Cars/Vans/    Jeeps', 
                'City Bus  ', 'Long Distance Bus', 'Institutional/Company Bus', 
                'Mini Bus', 'LCV', '2 Axle', '3 Axle', 'Multi Axle', 'Tractor'
            ]
            
            for col in vehicle_columns:
                if col in df.columns:
                    processed_df[col.lower().replace('/', '_').replace(' ', '_').strip('_')] = pd.to_numeric(df[col], errors='coerce').fillna(0)
                else:
                    processed_df[col.lower().replace('/', '_').replace(' ', '_').strip('_')] = 0
            
            # Add target variable (PCU)
            if 'Total Veh. (PCU)' in df.columns:
                processed_df['target_pcu'] = pd.to_numeric(df['Total Veh. (PCU)'], errors='coerce').fillna(0)
            else:
                processed_df['target_pcu'] = 0
            
            # Add total vehicles
            if 'Total Veh. (No.)' in df.columns:
                processed_df['total_vehicles'] = pd.to_numeric(df['Total Veh. (No.)'], errors='coerce').fillna(0)
            else:
                processed_df['total_vehicles'] = 0
            
            # Remove rows with invalid data
            processed_df = processed_df[processed_df['target_pcu'] > 0]
            
            return processed_df
            
        except Exception as e:
            logger.error(f"Error processing {filename}: {e}")
            return None
    
    def extract_route_info(self, filename):
        """Extract route, lane type, and direction from filename"""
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
            'lane_type': lane_type,
            'direction': 'bidirectional'
        }
    
    def prepare_features(self):
        """Prepare features for machine learning"""
        if self.training_data.empty:
            return
        
        # Create feature columns
        self.feature_columns = [
            'hour', 'is_weekend', 'day_of_week',
            'two_wheelers', 'auto_rickshaws', 'cars_vans____jeeps',
            'city_bus__', 'long_distance_bus', 'institutional_company_bus',
            'mini_bus', 'lcv', '2_axle', '3_axle', 'multi_axle', 'tractor'
        ]
        
        # Add route encoding
        route_dummies = pd.get_dummies(self.training_data['route'], prefix='route')
        lane_dummies = pd.get_dummies(self.training_data['lane_type'], prefix='lane')
        
        # Combine all features
        self.X = self.training_data[self.feature_columns].copy()
        self.X = pd.concat([self.X, route_dummies, lane_dummies], axis=1)
        
        # Target variable
        self.y = self.training_data['target_pcu'].values
        
        # Handle missing values
        self.X = self.X.fillna(0)
        
        logger.info(f"Prepared {len(self.X)} samples with {len(self.X.columns)} features")
    
    def train_xgboost_model(self):
        """Train XGBoost model for traffic prediction"""
        if self.X.empty:
            logger.error("No training data available")
            return False
        
        try:
            logger.info("Training XGBoost model...")
            
            # Split data for training
            split_idx = int(len(self.X) * 0.8)
            X_train, X_test = self.X[:split_idx], self.X[split_idx:]
            y_train, y_test = self.y[:split_idx], self.y[split_idx:]
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train XGBoost model
            self.xgb_model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42
            )
            
            self.xgb_model.fit(X_train_scaled, y_train)
            
            # Evaluate model
            y_pred = self.xgb_model.predict(X_test_scaled)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            logger.info(f"XGBoost trained successfully - MAE: {mae:.2f}, RMSE: {rmse:.2f}")
            self.is_trained = True
            return True
            
        except Exception as e:
            logger.error(f"Error training XGBoost: {e}")
            return False
    
    def train_sarima_model(self):
        """Train SARIMA model for time series patterns"""
        try:
            logger.info("Training SARIMA model...")
            
            # Create time series from hourly data
            hourly_pcu = self.training_data.groupby('hour')['target_pcu'].mean().values
            
            # Train SARIMA model
            # (1,1,1) = AR, I, MA terms
            # (1,1,1,24) = seasonal terms for daily cycle
            self.sarima_model = ARIMA(hourly_pcu, order=(1,1,1), seasonal_order=(1,1,1,24))
            self.sarima_model = self.sarima_model.fit()
            
            logger.info("SARIMA model trained successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error training SARIMA: {e}")
            return False
    
    def predict_traffic(self, origin, destination, future_date, hour, lane_type='ML'):
        """Predict traffic using hybrid XGBoost + SARIMA approach"""
        if not self.is_trained:
            logger.error("Models not trained yet")
            return None
        
        try:
            # Parse future date
            if isinstance(future_date, str):
                future_date = datetime.strptime(future_date, '%Y-%m-%d')
            
            # Determine if weekend
            is_weekend = future_date.weekday() >= 5
            
            # Create feature vector for XGBoost
            features = pd.DataFrame({
                'hour': [hour],
                'is_weekend': [is_weekend],
                'day_of_week': [future_date.weekday()],
                'two_wheelers': [50],  # Default values
                'auto_rickshaws': [20],
                'cars_vans____jeeps': [100],
                'city_bus__': [5],
                'long_distance_bus': [2],
                'institutional_company_bus': [3],
                'mini_bus': [1],
                'lcv': [10],
                '2_axle': [2],
                '3_axle': [1],
                'multi_axle': [1],
                'tractor': [0]
            })
            
            # Add route and lane encoding
            route_key = f"route_{origin}_to_{destination}"
            lane_key = f"lane_{lane_type}"
            
            # Add dummy columns
            for col in self.X.columns:
                if col.startswith('route_') or col.startswith('lane_'):
                    features[col] = 0
            
            # Set the correct route and lane
            if route_key in features.columns:
                features[route_key] = 1
            if lane_key in features.columns:
                features[lane_key] = 1
            
            # Reorder columns to match training data
            features = features.reindex(columns=self.X.columns, fill_value=0)
            
            # Scale features
            features_scaled = self.scaler.transform(features)
            
            # Get XGBoost prediction
            xgb_prediction = self.xgb_model.predict(features_scaled)[0]
            
            # Get SARIMA prediction for time pattern
            sarima_prediction = self.sarima_model.forecast(steps=1)[0]
            
            # Combine predictions (weighted average)
            final_prediction = 0.7 * xgb_prediction + 0.3 * sarima_prediction
            
            # Apply growth factor for future years
            years_ahead = future_date.year - 2013
            growth_factor = (1 + 0.05) ** years_ahead
            final_prediction *= growth_factor
            
            # Determine traffic level
            if final_prediction < 50:
                traffic_level = "Low"
                color = "green"
            elif final_prediction < 100:
                traffic_level = "Medium"
                color = "yellow"
            elif final_prediction < 150:
                traffic_level = "High"
                color = "orange"
            else:
                traffic_level = "Severe"
                color = "red"
            
            return {
                'traffic_volume': round(final_prediction, 2),
                'traffic_level': traffic_level,
                'color': color,
                'route': f"{origin} to {destination}",
                'date': future_date.strftime('%Y-%m-%d'),
                'hour': hour,
                'lane_type': lane_type,
                'is_weekend': is_weekend,
                'prediction_method': 'XGBoost + SARIMA Hybrid',
                'xgb_prediction': round(xgb_prediction, 2),
                'sarima_prediction': round(sarima_prediction, 2),
                'growth_factor': round(growth_factor, 3)
            }
            
        except Exception as e:
            logger.error(f"Error in prediction: {e}")
            return None
    
    def save_models(self, model_dir="models"):
        """Save trained models"""
        model_path = Path(model_dir)
        model_path.mkdir(exist_ok=True)
        
        if self.xgb_model:
            self.xgb_model.save_model(model_path / "xgboost_traffic_model.json")
        
        if self.sarima_model:
            with open(model_path / "sarima_model.pkl", 'wb') as f:
                pickle.dump(self.sarima_model, f)
        
        with open(model_path / "scaler.pkl", 'wb') as f:
            pickle.dump(self.scaler, f)
        
        logger.info("Models saved successfully")
    
    def load_models(self, model_dir="models"):
        """Load pre-trained models"""
        model_path = Path(model_dir)
        
        try:
            if (model_path / "xgboost_traffic_model.json").exists():
                self.xgb_model = xgb.XGBRegressor()
                self.xgb_model.load_model(model_path / "xgboost_traffic_model.json")
            
            if (model_path / "sarima_model.pkl").exists():
                with open(model_path / "sarima_model.pkl", 'rb') as f:
                    self.sarima_model = pickle.load(f)
            
            if (model_path / "scaler.pkl").exists():
                with open(model_path / "scaler.pkl", 'rb') as f:
                    self.scaler = pickle.load(f)
            
            self.is_trained = True
            logger.info("Models loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            return False

# Test the advanced predictor
if __name__ == "__main__":
    # Initialize predictor
    predictor = AdvancedTrafficPredictor()
    
    # Train models
    if not predictor.load_models():  # Try to load existing models first
        predictor.train_xgboost_model()
        predictor.train_sarima_model()
        predictor.save_models()
    
    # Test prediction
    print("=== Testing Advanced Traffic Predictor ===")
    
    # Predict for future date
    result = predictor.predict_traffic(
        origin="marthahalli",
        destination="intel", 
        future_date="2025-06-15",
        hour=8,
        lane_type="ML"
    )
    
    if result:
        print(f"Route: {result['route']}")
        print(f"Date: {result['date']} at {result['hour']}:00")
        print(f"Traffic Volume: {result['traffic_volume']} PCU")
        print(f"Traffic Level: {result['traffic_level']}")
        print(f"Method: {result['prediction_method']}")
        print(f"XGBoost: {result['xgb_prediction']}, SARIMA: {result['sarima_prediction']}")
        print(f"Growth Factor: {result['growth_factor']}")
