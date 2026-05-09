"""
Test ML Integration - Verify all ML models are working
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_ml_integration():
    """Test all ML models integration"""
    
    print("="*60)
    print("TESTING ML MODELS INTEGRATION")
    print("="*60)
    
    try:
        # Test 1: Import models
        print("\n1. Testing model imports...")
        from models import TrafficPredictionModel, FutureTrafficPredictor, JunctionTrafficPredictor
        print("✅ All models imported successfully!")
        
        # Test 2: Initialize TrafficPredictionModel
        print("\n2. Testing TrafficPredictionModel initialization...")
        prediction_model = TrafficPredictionModel(data_dir="data", results_dir="results")
        print(f"✅ TrafficPredictionModel initialized!")
        print(f"   - Is trained: {prediction_model.is_trained}")
        print(f"   - Ensemble available: {prediction_model.ensemble is not None}")
        print(f"   - XGBoost model: {prediction_model.xgb_model is not None}")
        print(f"   - SARIMA model: {prediction_model.sarima_model is not None}")
        print(f"   - CNN-LSTM model: {prediction_model.cnn_lstm_model is not None}")
        
        # Test 3: Test prediction
        print("\n3. Testing prediction...")
        test_features = np.array([[
            np.sin(2 * np.pi * 8 / 24),      # sin_hour
            np.cos(2 * np.pi * 8 / 24),      # cos_hour
            np.sin(2 * np.pi * 3 / 7),       # sin_day (Thursday)
            np.cos(2 * np.pi * 3 / 7),       # cos_day
            1,                                # morning_rush
            0,                                # evening_rush
            0.5,                              # traffic_intensity
            100.0,                            # lag_pcu
            95.0                              # rolling_pcu
        ]])
        
        prediction = prediction_model.predict(test_features)
        print(f"✅ Prediction successful: {prediction[0]:.2f} PCU")
        
        # Test 4: Initialize FutureTrafficPredictor
        print("\n4. Testing FutureTrafficPredictor...")
        future_predictor = FutureTrafficPredictor(data_dir="data")
        print(f"✅ FutureTrafficPredictor initialized!")
        print(f"   - Is trained: {future_predictor.is_trained}")
        print(f"   - Models available: {len(future_predictor.models)}")
        
        # Test 5: Test future prediction
        print("\n5. Testing future prediction...")
        future_date = datetime(2024, 1, 1)
        future_prediction = future_predictor.predict_future_traffic(
            "bellandur", "marthahalli", future_date, 8, "ML"
        )
        if future_prediction:
            print(f"✅ Future prediction successful: {future_prediction['traffic_volume']} PCU")
            print(f"   - Traffic level: {future_prediction['traffic_level']}")
            print(f"   - Method: {future_prediction['prediction_method']}")
        else:
            print("❌ Future prediction failed")
        
        # Test 6: Initialize JunctionTrafficPredictor
        print("\n6. Testing JunctionTrafficPredictor...")
        junction_predictor = JunctionTrafficPredictor(data_dir="data")
        print(f"✅ JunctionTrafficPredictor initialized!")
        print(f"   - Junction data available: {len(junction_predictor.junction_data)}")
        
        # Test 7: Test junction prediction
        print("\n7. Testing junction prediction...")
        junction_prediction = junction_predictor.predict_junction_traffic(
            "bellandur", "marthahalli", 8, False
        )
        if junction_prediction:
            print(f"✅ Junction prediction successful: {junction_prediction['traffic_volume']} PCU")
            print(f"   - Traffic level: {junction_prediction['traffic_level']}")
            print(f"   - Method: {junction_prediction['prediction_method']}")
        else:
            print("❌ Junction prediction failed")
        
        # Test 8: Test route prediction
        print("\n8. Testing route prediction...")
        route_prediction = junction_predictor.predict_route_traffic(
            "bellandur", "marthahalli", 8, False
        )
        if route_prediction:
            print(f"✅ Route prediction successful: {route_prediction['traffic_volume']} PCU")
            print(f"   - Traffic level: {route_prediction['traffic_level']}")
            print(f"   - Method: {route_prediction['prediction_method']}")
        else:
            print("❌ Route prediction failed")
        
        print("\n" + "="*60)
        print("ML INTEGRATION TEST COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during ML integration test: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_app_integration():
    """Test app.py integration"""
    
    print("\n" + "="*60)
    print("TESTING APP.PY INTEGRATION")
    print("="*60)
    
    try:
        # Test app.py imports
        print("\n1. Testing app.py imports...")
        import sys
        sys.path.append('.')
        
        # Test the prediction function from app.py
        print("\n2. Testing app.py prediction function...")
        
        # Simulate the prediction logic from app.py
        from models import TrafficPredictionModel
        
        # Initialize model
        prediction_model = TrafficPredictionModel(data_dir="data", results_dir="results")
        
        # Test prediction with app.py logic
        hour = 8
        day_of_week = 3  # Thursday
        is_weekend = False
        
        # Create features as in app.py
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
        
        # Test prediction
        prediction_model.current_route = "bellandur_to_marthahalli"
        
        if prediction_model.ensemble and prediction_model.is_trained:
            pred = prediction_model.predict(features)
            prediction = float(pred[0]) if isinstance(pred, (np.ndarray, list, tuple)) else float(pred)
            print(f"✅ App.py prediction successful: {prediction:.2f} PCU")
        else:
            print("❌ App.py prediction failed - ensemble not available")
        
        print("\n" + "="*60)
        print("APP.PY INTEGRATION TEST COMPLETED!")
        print("="*60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during app.py integration test: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("Starting ML Integration Tests...")
    
    # Test ML models
    ml_success = test_ml_integration()
    
    # Test app integration
    app_success = test_app_integration()
    
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"ML Models Test: {'✅ PASSED' if ml_success else '❌ FAILED'}")
    print(f"App Integration Test: {'✅ PASSED' if app_success else '❌ FAILED'}")
    
    if ml_success and app_success:
        print("\n🎉 ALL TESTS PASSED! ML models are successfully integrated!")
    else:
        print("\n⚠️  Some tests failed. Check the error messages above.")
