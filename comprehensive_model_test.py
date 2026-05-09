"""
Comprehensive ML Model Testing System
Tests all ML models for accuracy and correctness
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import logging
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ComprehensiveModelTester:
    """Comprehensive testing system for all ML models"""
    
    def __init__(self, data_dir="data", results_dir="results"):
        self.data_dir = data_dir
        self.results_dir = results_dir
        self.test_results = {}
        self.prediction_model = None
        self.future_predictor = None
        self.junction_predictor = None
        self.empirical_stats = None
        
        # Initialize models
        self.initialize_models()
        self.load_empirical_stats()
    
    def initialize_models(self):
        """Initialize all ML models for testing"""
        print("="*60)
        print("INITIALIZING ML MODELS FOR TESTING")
        print("="*60)
        
        try:
            from models import TrafficPredictionModel, FutureTrafficPredictor, JunctionTrafficPredictor
            
            # Initialize main prediction model
            print("1. Initializing TrafficPredictionModel...")
            self.prediction_model = TrafficPredictionModel(data_dir=self.data_dir, results_dir=self.results_dir)
            print(f"   ✅ TrafficPredictionModel initialized - Trained: {self.prediction_model.is_trained}")
            
            # Initialize future predictor
            print("2. Initializing FutureTrafficPredictor...")
            self.future_predictor = FutureTrafficPredictor(data_dir=self.data_dir)
            print(f"   ✅ FutureTrafficPredictor initialized - Trained: {self.future_predictor.is_trained}")
            
            # Initialize junction predictor
            print("3. Initializing JunctionTrafficPredictor...")
            self.junction_predictor = JunctionTrafficPredictor(data_dir=self.data_dir)
            print(f"   ✅ JunctionTrafficPredictor initialized - Data: {len(self.junction_predictor.junction_data)}")
            
            print("✅ All ML models initialized successfully!")
            
        except Exception as e:
            print(f"❌ Error initializing ML models: {e}")
            import traceback
            traceback.print_exc()
    
    def load_empirical_stats(self):
        """Load empirical stats for comparison"""
        print("\n4. Loading empirical stats for comparison...")
        
        try:
            # Load processed CSV files
            processed_files = list(self.results_dir.glob("*_processed.csv"))
            if not processed_files:
                print("   ❌ No processed CSVs found")
                return False
            
            frames = []
            for f in processed_files:
                try:
                    df = pd.read_csv(f, on_bad_lines='skip')
                    frames.append(df)
                except Exception as e:
                    print(f"   ⚠️ Failed reading {f}: {e}")
            
            if not frames:
                print("   ❌ No valid data frames loaded")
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
            
            print(f"   ✅ Empirical stats loaded - Weekday: {len(weekday_by_hour)} hours, Weekend: {len(weekend_by_hour)} hours")
            return True
            
        except Exception as e:
            print(f"   ❌ Error loading empirical stats: {e}")
            return False
    
    def test_model_initialization(self):
        """Test 1: Model Initialization"""
        print("\n" + "="*60)
        print("TEST 1: MODEL INITIALIZATION")
        print("="*60)
        
        results = {
            'prediction_model': False,
            'future_predictor': False,
            'junction_predictor': False,
            'empirical_stats': False
        }
        
        # Test TrafficPredictionModel
        if self.prediction_model:
            results['prediction_model'] = True
            print("✅ TrafficPredictionModel: Initialized")
            print(f"   - Is trained: {self.prediction_model.is_trained}")
            print(f"   - XGBoost model: {self.prediction_model.xgb_model is not None}")
            print(f"   - SARIMA model: {self.prediction_model.sarima_model is not None}")
            print(f"   - CNN-LSTM model: {self.prediction_model.cnn_lstm_model is not None}")
            print(f"   - Ensemble: {self.prediction_model.ensemble is not None}")
        else:
            print("❌ TrafficPredictionModel: Failed to initialize")
        
        # Test FutureTrafficPredictor
        if self.future_predictor:
            results['future_predictor'] = True
            print("✅ FutureTrafficPredictor: Initialized")
            print(f"   - Is trained: {self.future_predictor.is_trained}")
            print(f"   - Models available: {len(self.future_predictor.models)}")
        else:
            print("❌ FutureTrafficPredictor: Failed to initialize")
        
        # Test JunctionTrafficPredictor
        if self.junction_predictor:
            results['junction_predictor'] = True
            print("✅ JunctionTrafficPredictor: Initialized")
            print(f"   - Junction data: {len(self.junction_predictor.junction_data)}")
        else:
            print("❌ JunctionTrafficPredictor: Failed to initialize")
        
        # Test Empirical Stats
        if self.empirical_stats:
            results['empirical_stats'] = True
            print("✅ Empirical Stats: Loaded")
            print(f"   - Weekday hours: {len(self.empirical_stats['weekday']['by_hour'])}")
            print(f"   - Weekend hours: {len(self.empirical_stats['weekend']['by_hour'])}")
        else:
            print("❌ Empirical Stats: Failed to load")
        
        self.test_results['initialization'] = results
        return all(results.values())
    
    def test_prediction_accuracy(self):
        """Test 2: Prediction Accuracy"""
        print("\n" + "="*60)
        print("TEST 2: PREDICTION ACCURACY")
        print("="*60)
        
        if not self.prediction_model or not self.prediction_model.is_trained:
            print("❌ Cannot test accuracy - Prediction model not available")
            return False
        
        if not self.empirical_stats:
            print("❌ Cannot test accuracy - Empirical stats not available")
            return False
        
        # Test predictions for different hours
        test_hours = [6, 8, 12, 17, 20, 22]
        accuracy_results = []
        
        print("Testing prediction accuracy for different hours...")
        
        for hour in test_hours:
            try:
                # Get empirical data
                empirical_weekday = self.empirical_stats['weekday']['by_hour'].get(hour, {}).get('avg_pcu', 0)
                empirical_weekend = self.empirical_stats['weekend']['by_hour'].get(hour, {}).get('avg_pcu', 0)
                
                # Get ML predictions
                ml_weekday = self.predict_with_ml(hour, False)
                ml_weekend = self.predict_with_ml(hour, True)
                
                if ml_weekday is not None and ml_weekend is not None:
                    # Calculate accuracy metrics
                    weekday_error = abs(ml_weekday - empirical_weekday) / empirical_weekday * 100 if empirical_weekday > 0 else 0
                    weekend_error = abs(ml_weekend - empirical_weekend) / empirical_weekend * 100 if empirical_weekend > 0 else 0
                    
                    accuracy_results.append({
                        'hour': hour,
                        'weekday_empirical': empirical_weekday,
                        'weekday_ml': ml_weekday,
                        'weekday_error': weekday_error,
                        'weekend_empirical': empirical_weekend,
                        'weekend_ml': ml_weekend,
                        'weekend_error': weekend_error
                    })
                    
                    print(f"   Hour {hour:2d}: Weekday - Empirical: {empirical_weekday:6.1f}, ML: {ml_weekday:6.1f}, Error: {weekday_error:5.1f}%")
                    print(f"              Weekend - Empirical: {empirical_weekend:6.1f}, ML: {ml_weekend:6.1f}, Error: {weekend_error:5.1f}%")
                else:
                    print(f"   Hour {hour:2d}: ❌ ML prediction failed")
            
            except Exception as e:
                print(f"   Hour {hour:2d}: ❌ Error - {e}")
        
        # Calculate overall accuracy
        if accuracy_results:
            avg_weekday_error = np.mean([r['weekday_error'] for r in accuracy_results])
            avg_weekend_error = np.mean([r['weekend_error'] for r in accuracy_results])
            overall_error = (avg_weekday_error + avg_weekend_error) / 2
            
            print(f"\n📊 ACCURACY SUMMARY:")
            print(f"   - Average Weekday Error: {avg_weekday_error:.1f}%")
            print(f"   - Average Weekend Error: {avg_weekend_error:.1f}%")
            print(f"   - Overall Average Error: {overall_error:.1f}%")
            
            # Determine if accuracy is acceptable
            accuracy_acceptable = overall_error < 50  # Less than 50% error is acceptable
            print(f"   - Accuracy Status: {'✅ ACCEPTABLE' if accuracy_acceptable else '❌ NEEDS IMPROVEMENT'}")
            
            self.test_results['accuracy'] = {
                'results': accuracy_results,
                'avg_weekday_error': avg_weekday_error,
                'avg_weekend_error': avg_weekend_error,
                'overall_error': overall_error,
                'acceptable': accuracy_acceptable
            }
            
            return accuracy_acceptable
        else:
            print("❌ No accuracy results available")
            return False
    
    def test_prediction_consistency(self):
        """Test 3: Prediction Consistency"""
        print("\n" + "="*60)
        print("TEST 3: PREDICTION CONSISTENCY")
        print("="*60)
        
        if not self.prediction_model or not self.prediction_model.is_trained:
            print("❌ Cannot test consistency - Prediction model not available")
            return False
        
        # Test same input multiple times
        test_hour = 8
        test_is_weekend = False
        predictions = []
        
        print(f"Testing consistency for hour {test_hour} (weekday)...")
        
        for i in range(10):
            try:
                pred = self.predict_with_ml(test_hour, test_is_weekend)
                if pred is not None:
                    predictions.append(pred)
                    print(f"   Run {i+1:2d}: {pred:6.1f} PCU")
                else:
                    print(f"   Run {i+1:2d}: ❌ Failed")
            except Exception as e:
                print(f"   Run {i+1:2d}: ❌ Error - {e}")
        
        if len(predictions) >= 5:
            # Calculate consistency metrics
            mean_pred = np.mean(predictions)
            std_pred = np.std(predictions)
            cv = (std_pred / mean_pred) * 100 if mean_pred > 0 else 0
            
            print(f"\n📊 CONSISTENCY SUMMARY:")
            print(f"   - Mean Prediction: {mean_pred:.1f} PCU")
            print(f"   - Standard Deviation: {std_pred:.1f} PCU")
            print(f"   - Coefficient of Variation: {cv:.1f}%")
            
            # Determine if consistency is acceptable
            consistency_acceptable = cv < 10  # Less than 10% variation is acceptable
            print(f"   - Consistency Status: {'✅ CONSISTENT' if consistency_acceptable else '❌ INCONSISTENT'}")
            
            self.test_results['consistency'] = {
                'predictions': predictions,
                'mean': mean_pred,
                'std': std_pred,
                'cv': cv,
                'acceptable': consistency_acceptable
            }
            
            return consistency_acceptable
        else:
            print("❌ Insufficient predictions for consistency test")
            return False
    
    def test_future_predictions(self):
        """Test 4: Future Predictions"""
        print("\n" + "="*60)
        print("TEST 4: FUTURE PREDICTIONS")
        print("="*60)
        
        if not self.future_predictor or not self.future_predictor.is_trained:
            print("❌ Cannot test future predictions - Future predictor not available")
            return False
        
        # Test future predictions for different years
        test_years = [2024, 2030, 2040]
        test_hour = 8
        future_results = []
        
        print(f"Testing future predictions for hour {test_hour}...")
        
        for year in test_years:
            try:
                # Test weekday prediction
                weekday_pred = self.future_predictor.predict_future_traffic(
                    "bellandur", "marthahalli", datetime(year, 1, 1), test_hour, "ML"
                )
                
                # Test weekend prediction
                weekend_pred = self.future_predictor.predict_future_traffic(
                    "bellandur", "marthahalli", datetime(year, 1, 6), test_hour, "ML"
                )
                
                if weekday_pred and weekend_pred:
                    future_results.append({
                        'year': year,
                        'weekday': weekday_pred['traffic_volume'],
                        'weekend': weekend_pred['traffic_volume'],
                        'weekday_level': weekday_pred['traffic_level'],
                        'weekend_level': weekend_pred['traffic_level']
                    })
                    
                    print(f"   {year}: Weekday - {weekday_pred['traffic_volume']:6.1f} PCU ({weekday_pred['traffic_level']})")
                    print(f"         Weekend - {weekend_pred['traffic_volume']:6.1f} PCU ({weekend_pred['traffic_level']})")
                else:
                    print(f"   {year}: ❌ Prediction failed")
            
            except Exception as e:
                print(f"   {year}: ❌ Error - {e}")
        
        if future_results:
            # Check if predictions show reasonable growth
            years = [r['year'] for r in future_results]
            weekday_pcus = [r['weekday'] for r in future_results]
            weekend_pcus = [r['weekend'] for r in future_results]
            
            # Calculate growth rates
            weekday_growth = []
            weekend_growth = []
            
            for i in range(1, len(future_results)):
                prev_weekday = future_results[i-1]['weekday']
                curr_weekday = future_results[i]['weekday']
                prev_weekend = future_results[i-1]['weekend']
                curr_weekend = future_results[i]['weekend']
                
                if prev_weekday > 0 and prev_weekend > 0:
                    weekday_growth.append((curr_weekday - prev_weekday) / prev_weekday * 100)
                    weekend_growth.append((curr_weekend - prev_weekend) / prev_weekend * 100)
            
            print(f"\n📊 FUTURE PREDICTION SUMMARY:")
            print(f"   - Weekday Growth Rates: {[f'{g:.1f}%' for g in weekday_growth]}")
            print(f"   - Weekend Growth Rates: {[f'{g:.1f}%' for g in weekend_growth]}")
            
            # Check if growth is reasonable (positive and not too extreme)
            avg_weekday_growth = np.mean(weekday_growth) if weekday_growth else 0
            avg_weekend_growth = np.mean(weekend_growth) if weekend_growth else 0
            
            growth_reasonable = 0 < avg_weekday_growth < 100 and 0 < avg_weekend_growth < 100
            print(f"   - Growth Status: {'✅ REASONABLE' if growth_reasonable else '❌ UNREALISTIC'}")
            
            self.test_results['future_predictions'] = {
                'results': future_results,
                'weekday_growth': weekday_growth,
                'weekend_growth': weekend_growth,
                'avg_weekday_growth': avg_weekday_growth,
                'avg_weekend_growth': avg_weekend_growth,
                'reasonable': growth_reasonable
            }
            
            return growth_reasonable
        else:
            print("❌ No future prediction results available")
            return False
    
    def test_junction_predictions(self):
        """Test 5: Junction Predictions"""
        print("\n" + "="*60)
        print("TEST 5: JUNCTION PREDICTIONS")
        print("="*60)
        
        if not self.junction_predictor:
            print("❌ Cannot test junction predictions - Junction predictor not available")
            return False
        
        # Test junction predictions for different hours
        test_hours = [6, 8, 12, 17, 20, 22]
        junction_results = []
        
        print("Testing junction predictions for different hours...")
        
        for hour in test_hours:
            try:
                # Test weekday prediction
                weekday_pred = self.junction_predictor.predict_junction_traffic(
                    "bellandur", "marthahalli", hour, False
                )
                
                # Test weekend prediction
                weekend_pred = self.junction_predictor.predict_junction_traffic(
                    "bellandur", "marthahalli", hour, True
                )
                
                if weekday_pred and weekend_pred:
                    junction_results.append({
                        'hour': hour,
                        'weekday': weekday_pred['traffic_volume'],
                        'weekend': weekend_pred['traffic_volume'],
                        'weekday_level': weekday_pred['traffic_level'],
                        'weekend_level': weekend_pred['traffic_level']
                    })
                    
                    print(f"   Hour {hour:2d}: Weekday - {weekday_pred['traffic_volume']:6.1f} PCU ({weekday_pred['traffic_level']})")
                    print(f"              Weekend - {weekend_pred['traffic_volume']:6.1f} PCU ({weekend_pred['traffic_level']})")
                else:
                    print(f"   Hour {hour:2d}: ❌ Prediction failed")
            
            except Exception as e:
                print(f"   Hour {hour:2d}: ❌ Error - {e}")
        
        if junction_results:
            print(f"\n📊 JUNCTION PREDICTION SUMMARY:")
            print(f"   - Successful predictions: {len(junction_results)}/{len(test_hours)*2}")
            print(f"   - Average Weekday PCU: {np.mean([r['weekday'] for r in junction_results]):.1f}")
            print(f"   - Average Weekend PCU: {np.mean([r['weekend'] for r in junction_results]):.1f}")
            
            # Check if predictions are reasonable
            weekday_pcus = [r['weekday'] for r in junction_results]
            weekend_pcus = [r['weekend'] for r in junction_results]
            
            reasonable = (0 < np.mean(weekday_pcus) < 10000 and 
                        0 < np.mean(weekend_pcus) < 10000 and
                        len(junction_results) >= len(test_hours) * 0.8)
            
            print(f"   - Prediction Status: {'✅ REASONABLE' if reasonable else '❌ NEEDS REVIEW'}")
            
            self.test_results['junction_predictions'] = {
                'results': junction_results,
                'success_rate': len(junction_results) / (len(test_hours) * 2),
                'avg_weekday': np.mean(weekday_pcus),
                'avg_weekend': np.mean(weekend_pcus),
                'reasonable': reasonable
            }
            
            return reasonable
        else:
            print("❌ No junction prediction results available")
            return False
    
    def predict_with_ml(self, hour, is_weekend=False):
        """Helper method to make ML predictions"""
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
    
    def generate_test_report(self):
        """Generate comprehensive test report"""
        print("\n" + "="*60)
        print("COMPREHENSIVE TEST REPORT")
        print("="*60)
        
        # Count passed tests
        passed_tests = 0
        total_tests = 5
        
        if self.test_results.get('initialization', {}).get('prediction_model', False):
            passed_tests += 1
            print("✅ Test 1: Model Initialization - PASSED")
        else:
            print("❌ Test 1: Model Initialization - FAILED")
        
        if self.test_results.get('accuracy', {}).get('acceptable', False):
            passed_tests += 1
            print("✅ Test 2: Prediction Accuracy - PASSED")
        else:
            print("❌ Test 2: Prediction Accuracy - FAILED")
        
        if self.test_results.get('consistency', {}).get('acceptable', False):
            passed_tests += 1
            print("✅ Test 3: Prediction Consistency - PASSED")
        else:
            print("❌ Test 3: Prediction Consistency - FAILED")
        
        if self.test_results.get('future_predictions', {}).get('reasonable', False):
            passed_tests += 1
            print("✅ Test 4: Future Predictions - PASSED")
        else:
            print("❌ Test 4: Future Predictions - FAILED")
        
        if self.test_results.get('junction_predictions', {}).get('reasonable', False):
            passed_tests += 1
            print("✅ Test 5: Junction Predictions - PASSED")
        else:
            print("❌ Test 5: Junction Predictions - FAILED")
        
        print(f"\n📊 OVERALL RESULTS: {passed_tests}/{total_tests} tests passed")
        
        if passed_tests == total_tests:
            print("🎉 ALL TESTS PASSED! Your ML models are working correctly!")
        elif passed_tests >= total_tests * 0.8:
            print("⚠️  MOSTLY WORKING: Most tests passed, minor issues detected")
        else:
            print("❌ NEEDS ATTENTION: Multiple issues detected, review required")
        
        return passed_tests == total_tests
    
    def run_all_tests(self):
        """Run all tests"""
        print("🚀 STARTING COMPREHENSIVE ML MODEL TESTING")
        print("="*60)
        
        # Run all tests
        self.test_model_initialization()
        self.test_prediction_accuracy()
        self.test_prediction_consistency()
        self.test_future_predictions()
        self.test_junction_predictions()
        
        # Generate report
        return self.generate_test_report()

def main():
    """Main function to run comprehensive tests"""
    tester = ComprehensiveModelTester()
    success = tester.run_all_tests()
    
    if success:
        print("\n🎉 ALL ML MODELS ARE WORKING CORRECTLY!")
    else:
        print("\n⚠️  SOME ISSUES DETECTED - REVIEW TEST RESULTS ABOVE")

if __name__ == "__main__":
    main()
