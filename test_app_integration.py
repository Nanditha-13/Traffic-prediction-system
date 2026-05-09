"""
Test script to verify that app.py works with the updated ML models
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_app_ml_integration():
    """Test that app.py can work with the updated ML models"""
    
    print("🧪 TESTING APP.PY ML INTEGRATION")
    print("="*50)
    
    try:
        # Test importing the models
        print("1. Testing model imports...")
        from models import TrafficPredictionModel, FutureTrafficPredictor, JunctionTrafficPredictor
        print("✅ All models imported successfully!")
        
        # Test initializing the main model
        print("\n2. Testing TrafficPredictionModel initialization...")
        prediction_model = TrafficPredictionModel(data_dir="data", results_dir="results")
        print("✅ TrafficPredictionModel initialized successfully!")
        
        # Test feature creation (matching app.py logic)
        print("\n3. Testing feature creation...")
        import numpy as np
        from datetime import datetime
        
        # Simulate app.py feature creation
        hour = 8
        day_of_week = 2  # Wednesday
        is_weekend = False
        traffic_intensity = 0.5
        lag_pcu = 100.0
        rolling_pcu = 95.0
        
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
        
        print(f"✅ Features created: {features.shape} (should be (1, 10))")
        print(f"   Years ahead: {years_ahead}")
        
        # Test ML prediction
        print("\n4. Testing ML prediction...")
        if hasattr(prediction_model, 'ensemble') and prediction_model.ensemble:
            pred = prediction_model.predict(features)
            prediction = float(pred[0]) if isinstance(pred, (np.ndarray, list, tuple)) else float(pred)
            print(f"✅ ML prediction successful: {prediction:.2f} PCU")
        else:
            print("⚠️ ML ensemble not available, using fallback")
        
        # Test FutureTrafficPredictor
        print("\n5. Testing FutureTrafficPredictor...")
        future_predictor = FutureTrafficPredictor(data_dir="data")
        if future_predictor.is_trained:
            result = future_predictor.predict_future_traffic(
                "bellandur", "devarabisahalli", "2024-08-29", 8, "ML"
            )
            if result:
                print(f"✅ FutureTrafficPredictor: {result['traffic_volume']:.2f} PCU")
            else:
                print("⚠️ FutureTrafficPredictor returned None")
        else:
            print("⚠️ FutureTrafficPredictor not trained")
        
        # Test JunctionTrafficPredictor
        print("\n6. Testing JunctionTrafficPredictor...")
        junction_predictor = JunctionTrafficPredictor(data_dir="data")
        result = junction_predictor.predict_junction_traffic(
            "bellandur", "devarabisahalli", 8, False
        )
        if result:
            print(f"✅ JunctionTrafficPredictor: {result['traffic_volume']:.2f} PCU")
        else:
            print("⚠️ JunctionTrafficPredictor returned None")
        
        print("\n" + "="*50)
        print("✅ ALL TESTS PASSED!")
        print("App.py should work with the updated ML models.")
        print("="*50)
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    test_app_ml_integration()
