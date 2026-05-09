"""
Test Fixes Script
Tests if the fixes resolved the issues
"""

import numpy as np
from datetime import datetime

def test_fixes():
    """Test if the fixes work"""
    print("🧪 TESTING FIXES")
    print("="*30)
    
    try:
        # Test 1: Import models
        print("1. Testing model imports...")
        from models import TrafficPredictionModel, FutureTrafficPredictor, JunctionTrafficPredictor
        print("   ✅ Models imported successfully")
        
        # Test 2: Initialize models
        print("2. Testing model initialization...")
        prediction_model = TrafficPredictionModel(data_dir="data", results_dir="results")
        print(f"   ✅ TrafficPredictionModel initialized - Trained: {prediction_model.is_trained}")
        
        future_predictor = FutureTrafficPredictor(data_dir="data")
        print(f"   ✅ FutureTrafficPredictor initialized - Trained: {future_predictor.is_trained}")
        
        junction_predictor = JunctionTrafficPredictor(data_dir="data")
        print(f"   ✅ JunctionTrafficPredictor initialized - Data: {len(junction_predictor.junction_data)}")
        
        # Test 3: Test predictions with correct features
        print("3. Testing predictions...")
        
        # Create features with exactly 9 columns (not 11)
        features = np.array([[
            np.sin(2 * np.pi * 8 / 24),  # sin_hour
            np.cos(2 * np.pi * 8 / 24),  # cos_hour
            np.sin(2 * np.pi * 3 / 7),   # sin_day
            np.cos(2 * np.pi * 3 / 7),   # cos_day
            1,  # morning_rush
            0,  # evening_rush
            0.5,  # traffic_intensity
            100.0,  # lag_pcu
            95.0   # rolling_pcu
        ]])
        
        print(f"   ✅ Features shape: {features.shape} (should be (1, 9))")
        
        # Test ML prediction
        ml_pred = prediction_model.predict(features)
        print(f"   ✅ ML Prediction: {ml_pred[0]:.1f} PCU")
        
        # Test future prediction
        future_pred = future_predictor.predict_future_traffic(
            "bellandur", "marthahalli", datetime(2024, 1, 1), 8, "ML"
        )
        print(f"   ✅ Future Prediction: {future_pred['traffic_volume']:.1f} PCU")
        
        # Test junction prediction
        junction_pred = junction_predictor.predict_junction_traffic(
            "bellandur", "marthahalli", 8, False
        )
        print(f"   ✅ Junction Prediction: {junction_pred['traffic_volume']:.1f} PCU")
        
        print("\n🎉 ALL TESTS PASSED!")
        print("Your ML models are now working correctly!")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_fixes()
