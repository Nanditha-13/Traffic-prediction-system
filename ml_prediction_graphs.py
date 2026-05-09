"""
ML PREDICTION GRAPHS: Using Your Integrated ML Models
Shows predictions from XGBoost + SARIMA + CNN-LSTM ensemble
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (15, 8)
plt.rcParams['font.size'] = 12

class MLPredictionGraphs:
    """Generate graphs using your integrated ML models"""
    
    def __init__(self, data_dir="data", results_dir="results"):
        self.data_dir = Path(data_dir)
        self.results_dir = Path(results_dir)
        self.prediction_model = None
        self.future_predictor = None
        self.junction_predictor = None
        self.empirical_stats = None
        
        # Initialize ML models
        self.initialize_ml_models()
        self.load_empirical_stats()
    
    def initialize_ml_models(self):
        """Initialize all ML models"""
        print("Initializing ML models...")
        
        try:
            from models import TrafficPredictionModel, FutureTrafficPredictor, JunctionTrafficPredictor
            
            # Initialize main prediction model
            self.prediction_model = TrafficPredictionModel(data_dir="data", results_dir="results")
            print(f"✅ TrafficPredictionModel initialized - Trained: {self.prediction_model.is_trained}")
            
            # Initialize future predictor
            self.future_predictor = FutureTrafficPredictor(data_dir="data")
            print(f"✅ FutureTrafficPredictor initialized - Trained: {self.future_predictor.is_trained}")
            
            # Initialize junction predictor
            self.junction_predictor = JunctionTrafficPredictor(data_dir="data")
            print(f"✅ JunctionTrafficPredictor initialized - Data: {len(self.junction_predictor.junction_data)}")
            
        except Exception as e:
            print(f"❌ Error initializing ML models: {e}")
            self.prediction_model = None
            self.future_predictor = None
            self.junction_predictor = None
    
    def load_empirical_stats(self):
        """Load empirical stats for comparison"""
        print("Loading empirical stats...")
        
        try:
            # Load processed CSV files
            processed_files = list(self.results_dir.glob("*_processed.csv"))
            if not processed_files:
                print("No processed CSVs found")
                return False
            
            frames = []
            for f in processed_files:
                try:
                    df = pd.read_csv(f, on_bad_lines='skip')
                    frames.append(df)
                except Exception as e:
                    print(f"Failed reading {f}: {e}")
            
            if not frames:
                return False
            
            df = pd.concat(frames, ignore_index=True)
            
            # Process data
            if 'hour' not in df.columns:
                if 'time' in df.columns:
                    df['hour'] = pd.to_datetime(df['time'], errors='coerce').dt.hour
                elif 'timestamp' in df.columns:
                    df['hour'] = pd.to_datetime(df['timestamp'], errors='coerce').dt.hour
                else:
                    df['hour'] = 0
            
            if 'day_of_week' not in df.columns:
                if 'date' in df.columns:
                    df['day_of_week'] = pd.to_datetime(df['date'], errors='coerce').dt.weekday
                else:
                    df['day_of_week'] = 0
            
            df['is_weekend'] = df['day_of_week'] >= 5
            
            if 'total_pcu' not in df.columns:
                pcu_cols = [c for c in df.columns if c.endswith('_pcu')]
                if pcu_cols:
                    df['total_pcu'] = df[pcu_cols].sum(axis=1)
                else:
                    df['total_pcu'] = pd.NA
            
            # Separate weekday and weekend data
            weekday_data = df[df['is_weekend'] == False]
            weekend_data = df[df['is_weekend'] == True]
            
            # Calculate stats
            weekday_by_hour = {}
            if not weekday_data.empty:
                for hour, hdf in weekday_data.groupby('hour'):
                    if pd.isna(hour):
                        continue
                    hour_int = int(hour)
                    if hour_int < 0 or hour_int > 23:
                        continue
                    
                    avg_pcu = float(hdf['total_pcu'].mean()) if len(hdf) else 0.0
                    weekday_by_hour[hour_int] = {'avg_pcu': avg_pcu}
            
            weekend_by_hour = {}
            if not weekend_data.empty:
                for hour, hdf in weekend_data.groupby('hour'):
                    if pd.isna(hour):
                        continue
                    hour_int = int(hour)
                    if hour_int < 0 or hour_int > 23:
                        continue
                    
                    avg_pcu = float(hdf['total_pcu'].mean()) if len(hdf) else 0.0
                    weekend_by_hour[hour_int] = {'avg_pcu': avg_pcu}
            
            self.empirical_stats = {
                'weekday': {'by_hour': weekday_by_hour},
                'weekend': {'by_hour': weekend_by_hour}
            }
            
            print(f"✅ Empirical stats loaded - Weekday: {len(weekday_by_hour)} hours, Weekend: {len(weekend_by_hour)} hours")
            return True
            
        except Exception as e:
            print(f"❌ Error loading empirical stats: {e}")
            return False
    
    def predict_with_ml(self, hour, is_weekend=False):
        """Make prediction using ML models"""
        if not self.prediction_model or not self.prediction_model.is_trained:
            return None
        
        try:
            day_of_week = 5 if is_weekend else 3
            
            # Create features
            features = np.array([[
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24),
                np.sin(2 * np.pi * day_of_week / 7),
                np.cos(2 * np.pi * day_of_week / 7),
                1 if 8 <= hour <= 10 else 0,
                1 if 17 <= hour <= 19 else 0,
                0.5,  # traffic_intensity
                100.0,  # lag_pcu
                0.0,    # lag_flow
                95.0,   # rolling_pcu
                0.0     # rolling_flow
            ]])
            
            # Make prediction
            prediction = self.prediction_model.predict(features)
            return float(prediction[0])
        
        except Exception as e:
            print(f"Error in ML prediction: {e}")
            return None
    
    def predict_future_with_ml(self, year, hour, is_weekend=False):
        """Make future prediction using ML models"""
        if not self.future_predictor or not self.future_predictor.is_trained:
            return None
        
        try:
            future_date = datetime(year, 1, 1)
            prediction = self.future_predictor.predict_future_traffic(
                "bellandur", "marthahalli", future_date, hour, "ML"
            )
            return prediction['traffic_volume'] if prediction else None
        
        except Exception as e:
            print(f"Error in future ML prediction: {e}")
            return None
    
    def generate_ml_predictions(self):
        """Generate predictions using ML models"""
        print("Generating ML predictions...")
        
        predictions = {
            'current': {'weekday': {}, 'weekend': {}},
            'future': {'2024': {'weekday': {}, 'weekend': {}},
                      '2030': {'weekday': {}, 'weekend': {}},
                      '2040': {'weekday': {}, 'weekend': {}}}
        }
        
        # Generate current predictions
        for hour in range(24):
            # Weekday prediction
            weekday_pred = self.predict_with_ml(hour, False)
            if weekday_pred:
                predictions['current']['weekday'][hour] = weekday_pred
            
            # Weekend prediction
            weekend_pred = self.predict_with_ml(hour, True)
            if weekend_pred:
                predictions['current']['weekend'][hour] = weekend_pred
        
        # Generate future predictions
        for year in [2024, 2030, 2040]:
            for hour in range(24):
                # Weekday prediction
                weekday_pred = self.predict_future_with_ml(year, hour, False)
                if weekday_pred:
                    predictions['future'][str(year)]['weekday'][hour] = weekday_pred
                
                # Weekend prediction
                weekend_pred = self.predict_future_with_ml(year, hour, True)
                if weekend_pred:
                    predictions['future'][str(year)]['weekend'][hour] = weekend_pred
        
        return predictions
    
    def plot_ml_predictions(self):
        """Plot ML predictions"""
        if not self.prediction_model or not self.prediction_model.is_trained:
            print("❌ ML models not available!")
            return
        
        # Generate predictions
        predictions = self.generate_ml_predictions()
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(20, 15))
        fig.suptitle('ML Model Predictions: XGBoost + SARIMA + CNN-LSTM Ensemble', 
                    fontsize=20, fontweight='bold', y=0.98)
        
        # Plot 1: Current ML Predictions vs Historical
        print("Generating current ML predictions vs historical...")
        
        # Historical data
        if self.empirical_stats:
            historical_weekday = self.empirical_stats['weekday']['by_hour']
            hours = list(historical_weekday.keys())
            historical_pcu = [historical_weekday[h]['avg_pcu'] for h in hours]
            
            axes[0, 0].plot(hours, historical_pcu, 
                           marker='o', linewidth=3, markersize=6, 
                           color='#2E86AB', label='Historical Data (Weekday)', alpha=0.8)
        
        # ML predictions
        if predictions['current']['weekday']:
            ml_hours = list(predictions['current']['weekday'].keys())
            ml_pcu = [predictions['current']['weekday'][h] for h in ml_hours]
            
            axes[0, 0].plot(ml_hours, ml_pcu, 
                           marker='s', linewidth=2, markersize=5, 
                           color='#A23B72', label='ML Prediction (Weekday)', alpha=0.8)
        
        axes[0, 0].set_title('ML Predictions vs Historical Data (Weekday)', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Hour of Day')
        axes[0, 0].set_ylabel('Traffic Volume (PCU)')
        axes[0, 0].grid(True, alpha=0.3, linestyle='--')
        axes[0, 0].set_xticks(range(0, 24, 2))
        axes[0, 0].set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 2)], rotation=45)
        axes[0, 0].legend()
        
        # Add rush hour backgrounds
        axes[0, 0].axvspan(8, 10, alpha=0.1, color='orange')
        axes[0, 0].axvspan(17, 19, alpha=0.1, color='red')
        
        # Plot 2: Weekday vs Weekend ML Predictions
        print("Generating weekday vs weekend ML predictions...")
        
        if predictions['current']['weekday'] and predictions['current']['weekend']:
            weekday_hours = list(predictions['current']['weekday'].keys())
            weekday_pcu = [predictions['current']['weekday'][h] for h in weekday_hours]
            
            weekend_hours = list(predictions['current']['weekend'].keys())
            weekend_pcu = [predictions['current']['weekend'][h] for h in weekend_hours]
            
            axes[0, 1].plot(weekday_hours, weekday_pcu, 
                           marker='o', linewidth=3, markersize=6, 
                           color='#2E86AB', label='ML Weekday', alpha=0.8)
            
            axes[0, 1].plot(weekend_hours, weekend_pcu, 
                           marker='s', linewidth=3, markersize=6, 
                           color='#A23B72', label='ML Weekend', alpha=0.8)
        
        axes[0, 1].set_title('ML Predictions: Weekday vs Weekend', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Hour of Day')
        axes[0, 1].set_ylabel('Traffic Volume (PCU)')
        axes[0, 1].grid(True, alpha=0.3, linestyle='--')
        axes[0, 1].set_xticks(range(0, 24, 2))
        axes[0, 1].set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 2)], rotation=45)
        axes[0, 1].legend()
        
        # Add rush hour backgrounds
        axes[0, 1].axvspan(8, 10, alpha=0.1, color='orange')
        axes[0, 1].axvspan(17, 19, alpha=0.1, color='red')
        
        # Plot 3: Future ML Predictions
        print("Generating future ML predictions...")
        
        colors = ['#A23B72', '#F18F01', '#C73E1D', '#7209B7']
        for i, year in enumerate(['2024', '2030', '2040']):
            if year in predictions['future'] and predictions['future'][year]['weekday']:
                year_hours = list(predictions['future'][year]['weekday'].keys())
                year_pcu = [predictions['future'][year]['weekday'][h] for h in year_hours]
                
                axes[1, 0].plot(year_hours, year_pcu, 
                               marker='o', linewidth=2, markersize=4, 
                               color=colors[i % len(colors)], 
                               label=f'ML Prediction {year}', alpha=0.8)
        
        axes[1, 0].set_title('Future ML Predictions (Weekday)', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Hour of Day')
        axes[1, 0].set_ylabel('Traffic Volume (PCU)')
        axes[1, 0].grid(True, alpha=0.3, linestyle='--')
        axes[1, 0].set_xticks(range(0, 24, 2))
        axes[1, 0].set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 2)], rotation=45)
        axes[1, 0].legend()
        
        # Add rush hour backgrounds
        axes[1, 0].axvspan(8, 10, alpha=0.1, color='orange')
        axes[1, 0].axvspan(17, 19, alpha=0.1, color='red')
        
        # Plot 4: ML Model Performance
        print("Generating ML model performance...")
        
        # Calculate model performance metrics
        if self.empirical_stats and predictions['current']['weekday']:
            historical_weekday = self.empirical_stats['weekday']['by_hour']
            
            # Get common hours
            common_hours = set(historical_weekday.keys()) & set(predictions['current']['weekday'].keys())
            
            if common_hours:
                historical_values = [historical_weekday[h]['avg_pcu'] for h in common_hours]
                ml_values = [predictions['current']['weekday'][h] for h in common_hours]
                
                # Calculate metrics
                mae = np.mean(np.abs(np.array(historical_values) - np.array(ml_values)))
                mse = np.mean((np.array(historical_values) - np.array(ml_values)) ** 2)
                rmse = np.sqrt(mse)
                
                # Plot comparison
                axes[1, 1].scatter(historical_values, ml_values, alpha=0.6, s=50)
                axes[1, 1].plot([min(historical_values), max(historical_values)], 
                               [min(historical_values), max(historical_values)], 
                               'r--', alpha=0.8, label='Perfect Prediction')
                
                axes[1, 1].set_title(f'ML Model Performance\nMAE: {mae:.2f}, RMSE: {rmse:.2f}', 
                                    fontsize=14, fontweight='bold')
                axes[1, 1].set_xlabel('Historical PCU')
                axes[1, 1].set_ylabel('ML Predicted PCU')
                axes[1, 1].grid(True, alpha=0.3, linestyle='--')
                axes[1, 1].legend()
        
        plt.tight_layout()
        
        # Save the predictions graph
        plt.savefig('ml_prediction_graphs.png', dpi=300, bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        plt.savefig('ml_prediction_graphs.pdf', bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        print("ML prediction graphs saved as 'ml_prediction_graphs.png' and 'ml_prediction_graphs.pdf'")
        
        plt.show()
        
        # Print prediction statistics
        self.print_ml_statistics(predictions)
    
    def print_ml_statistics(self, predictions):
        """Print ML prediction statistics"""
        print("\n" + "="*60)
        print("ML MODEL PREDICTION STATISTICS")
        print("Using XGBoost + SARIMA + CNN-LSTM Ensemble")
        print("="*60)
        
        if predictions['current']['weekday']:
            weekday_predictions = predictions['current']['weekday']
            peak_hour = max(weekday_predictions.keys(), key=lambda h: weekday_predictions[h])
            peak_pcu = weekday_predictions[peak_hour]
            
            print(f"Current ML Predictions (Weekday):")
            print(f"- Peak Hour: {peak_hour}:00 (PCU: {peak_pcu:.1f})")
            print(f"- Average PCU: {np.mean(list(weekday_predictions.values())):.1f}")
            print(f"- Max PCU: {max(weekday_predictions.values()):.1f}")
        
        if predictions['current']['weekend']:
            weekend_predictions = predictions['current']['weekend']
            peak_hour = max(weekend_predictions.keys(), key=lambda h: weekend_predictions[h])
            peak_pcu = weekend_predictions[peak_hour]
            
            print(f"\nCurrent ML Predictions (Weekend):")
            print(f"- Peak Hour: {peak_hour}:00 (PCU: {peak_pcu:.1f})")
            print(f"- Average PCU: {np.mean(list(weekend_predictions.values())):.1f}")
            print(f"- Max PCU: {max(weekend_predictions.values()):.1f}")
        
        print(f"\nFuture ML Predictions:")
        for year in ['2024', '2030', '2040']:
            if year in predictions['future'] and predictions['future'][year]['weekday']:
                year_predictions = predictions['future'][year]['weekday']
                peak_hour = max(year_predictions.keys(), key=lambda h: year_predictions[h])
                peak_pcu = year_predictions[peak_hour]
                
                print(f"- {year}: Peak {peak_hour}:00 (PCU: {peak_pcu:.1f})")
        
        print("="*60)

def main():
    """Main function to generate ML prediction graphs"""
    print("="*60)
    print("ML PREDICTION GRAPHS")
    print("Using Your Integrated ML Models")
    print("="*60)
    
    # Initialize ML prediction graphs
    ml_graphs = MLPredictionGraphs()
    
    # Generate ML prediction graphs
    ml_graphs.plot_ml_predictions()
    
    print("\nML prediction analysis complete!")
    print("Graphs show predictions using your integrated ML models.")

if __name__ == "__main__":
    main()
