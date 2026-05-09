"""
Model Validation System
Validates ML models against historical data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import logging
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelValidator:
    """Validates ML models against historical data"""
    
    def __init__(self, data_dir="data", results_dir="results"):
        self.data_dir = Path(data_dir)
        self.results_dir = Path(results_dir)
        self.historical_data = None
        self.validation_results = {}
        
        # Load historical data
        self.load_historical_data()
    
    def load_historical_data(self):
        """Load historical data for validation"""
        print("Loading historical data for validation...")
        
        try:
            # Load processed CSV files
            processed_files = list(self.results_dir.glob("*_processed.csv"))
            if not processed_files:
                print("❌ No processed CSVs found")
                return False
            
            frames = []
            for f in processed_files:
                try:
                    df = pd.read_csv(f, on_bad_lines='skip')
                    frames.append(df)
                except Exception as e:
                    print(f"⚠️ Failed reading {f}: {e}")
            
            if not frames:
                print("❌ No valid data frames loaded")
                return False
            
            self.historical_data = pd.concat(frames, ignore_index=True)
            
            # Process data
            if 'hour' not in self.historical_data.columns:
                if 'time' in self.historical_data.columns:
                    self.historical_data['hour'] = pd.to_datetime(self.historical_data['time'], errors='coerce').dt.hour
                elif 'timestamp' in self.historical_data.columns:
                    self.historical_data['hour'] = pd.to_datetime(self.historical_data['timestamp'], errors='coerce').dt.hour
                else:
                    self.historical_data['hour'] = 0
            
            if 'day_of_week' not in self.historical_data.columns:
                if 'date' in self.historical_data.columns:
                    self.historical_data['day_of_week'] = pd.to_datetime(self.historical_data['date'], errors='coerce').dt.weekday
                else:
                    self.historical_data['day_of_week'] = 0
            
            self.historical_data['is_weekend'] = self.historical_data['day_of_week'] >= 5
            
            if 'total_pcu' not in self.historical_data.columns:
                pcu_cols = [c for c in self.historical_data.columns if c.endswith('_pcu')]
                if pcu_cols:
                    self.historical_data['total_pcu'] = self.historical_data[pcu_cols].sum(axis=1)
                else:
                    self.historical_data['total_pcu'] = pd.NA
            
            print(f"✅ Historical data loaded: {len(self.historical_data)} records")
            return True
            
        except Exception as e:
            print(f"❌ Error loading historical data: {e}")
            return False
    
    def validate_against_historical(self):
        """Validate ML predictions against historical data"""
        print("\n🔍 VALIDATING ML PREDICTIONS AGAINST HISTORICAL DATA")
        print("="*60)
        
        if self.historical_data is None:
            print("❌ No historical data available for validation")
            return False
        
        try:
            from models import TrafficPredictionModel
            prediction_model = TrafficPredictionModel(data_dir=self.data_dir, results_dir=self.results_dir)
            
            if not prediction_model.is_trained:
                print("❌ Prediction model not trained")
                return False
            
            # Sample historical data for validation
            sample_size = min(100, len(self.historical_data))
            sample_data = self.historical_data.sample(n=sample_size, random_state=42)
            
            print(f"Validating against {sample_size} historical records...")
            
            validation_results = []
            
            for idx, row in sample_data.iterrows():
                try:
                    hour = int(row['hour']) if not pd.isna(row['hour']) else 8
                    is_weekend = bool(row['is_weekend']) if not pd.isna(row['is_weekend']) else False
                    actual_pcu = float(row['total_pcu']) if not pd.isna(row['total_pcu']) else 0
                    
                    if actual_pcu <= 0:
                        continue
                    
                    # Create features for ML prediction
                    day_of_week = 5 if is_weekend else 3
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
                    
                    # Get ML prediction
                    ml_pred = prediction_model.predict(features)
                    predicted_pcu = float(ml_pred[0])
                    
                    # Calculate error metrics
                    absolute_error = abs(predicted_pcu - actual_pcu)
                    relative_error = (absolute_error / actual_pcu) * 100 if actual_pcu > 0 else 0
                    
                    validation_results.append({
                        'hour': hour,
                        'is_weekend': is_weekend,
                        'actual_pcu': actual_pcu,
                        'predicted_pcu': predicted_pcu,
                        'absolute_error': absolute_error,
                        'relative_error': relative_error
                    })
                    
                except Exception as e:
                    print(f"⚠️ Error validating record {idx}: {e}")
                    continue
            
            if not validation_results:
                print("❌ No valid validation results")
                return False
            
            # Calculate validation metrics
            actual_pcus = [r['actual_pcu'] for r in validation_results]
            predicted_pcus = [r['predicted_pcu'] for r in validation_results]
            relative_errors = [r['relative_error'] for r in validation_results]
            
            mae = np.mean([r['absolute_error'] for r in validation_results])
            mse = np.mean([(r['predicted_pcu'] - r['actual_pcu'])**2 for r in validation_results])
            rmse = np.sqrt(mse)
            mape = np.mean(relative_errors)
            
            # Calculate R² score
            ss_res = np.sum([(r['actual_pcu'] - r['predicted_pcu'])**2 for r in validation_results])
            ss_tot = np.sum([(r['actual_pcu'] - np.mean(actual_pcus))**2 for r in validation_results])
            r2_score = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            
            print(f"\n📊 VALIDATION METRICS:")
            print(f"   - Mean Absolute Error (MAE): {mae:.2f} PCU")
            print(f"   - Root Mean Square Error (RMSE): {rmse:.2f} PCU")
            print(f"   - Mean Absolute Percentage Error (MAPE): {mape:.1f}%")
            print(f"   - R² Score: {r2_score:.3f}")
            
            # Determine validation status
            validation_passed = (mape < 50 and r2_score > 0.3)  # Reasonable thresholds
            
            print(f"\n🎯 VALIDATION STATUS: {'✅ PASSED' if validation_passed else '❌ FAILED'}")
            
            if validation_passed:
                print("   Your ML models are accurately predicting traffic!")
            else:
                print("   Your ML models need improvement for better accuracy")
            
            self.validation_results = {
                'results': validation_results,
                'mae': mae,
                'rmse': rmse,
                'mape': mape,
                'r2_score': r2_score,
                'passed': validation_passed
            }
            
            return validation_passed
            
        except Exception as e:
            print(f"❌ Error during validation: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def generate_validation_plots(self):
        """Generate validation plots"""
        if not self.validation_results or not self.validation_results.get('results'):
            print("❌ No validation results available for plotting")
            return
        
        print("\n📊 GENERATING VALIDATION PLOTS...")
        
        results = self.validation_results['results']
        actual_pcus = [r['actual_pcu'] for r in results]
        predicted_pcus = [r['predicted_pcu'] for r in results]
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('ML Model Validation Results', fontsize=16, fontweight='bold')
        
        # 1. Actual vs Predicted Scatter Plot
        axes[0, 0].scatter(actual_pcus, predicted_pcus, alpha=0.6, color='blue')
        axes[0, 0].plot([min(actual_pcus), max(actual_pcus)], 
                       [min(actual_pcus), max(actual_pcus)], 'r--', lw=2)
        axes[0, 0].set_xlabel('Actual PCU')
        axes[0, 0].set_ylabel('Predicted PCU')
        axes[0, 0].set_title('Actual vs Predicted PCU')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Error Distribution
        errors = [r['predicted_pcu'] - r['actual_pcu'] for r in results]
        axes[0, 1].hist(errors, bins=20, alpha=0.7, color='green', edgecolor='black')
        axes[0, 1].axvline(0, color='red', linestyle='--', linewidth=2)
        axes[0, 1].set_xlabel('Prediction Error (PCU)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Error Distribution')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Hourly Performance
        hourly_errors = {}
        for r in results:
            hour = r['hour']
            if hour not in hourly_errors:
                hourly_errors[hour] = []
            hourly_errors[hour].append(r['relative_error'])
        
        hours = sorted(hourly_errors.keys())
        avg_errors = [np.mean(hourly_errors[h]) for h in hours]
        
        axes[1, 0].bar(hours, avg_errors, alpha=0.7, color='orange')
        axes[1, 0].set_xlabel('Hour of Day')
        axes[1, 0].set_ylabel('Average Error (%)')
        axes[1, 0].set_title('Error by Hour of Day')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Weekend vs Weekday Performance
        weekday_errors = [r['relative_error'] for r in results if not r['is_weekend']]
        weekend_errors = [r['relative_error'] for r in results if r['is_weekend']]
        
        axes[1, 1].boxplot([weekday_errors, weekend_errors], 
                           labels=['Weekday', 'Weekend'])
        axes[1, 1].set_ylabel('Relative Error (%)')
        axes[1, 1].set_title('Error by Day Type')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plt.savefig('validation_results.png', dpi=300, bbox_inches='tight')
        print("✅ Validation plots saved as 'validation_results.png'")
        
        plt.show()
    
    def run_validation(self):
        """Run complete validation"""
        print("🚀 STARTING MODEL VALIDATION")
        print("="*60)
        
        success = self.validate_against_historical()
        
        if success:
            self.generate_validation_plots()
            print("\n🎉 VALIDATION COMPLETED SUCCESSFULLY!")
        else:
            print("\n❌ VALIDATION FAILED - Review model performance")
        
        return success

def main():
    """Main function to run validation"""
    validator = ModelValidator()
    success = validator.run_validation()
    
    if success:
        print("\n✅ Your ML models are working correctly and accurately!")
    else:
        print("\n⚠️ Your ML models need improvement")

if __name__ == "__main__":
    main()
