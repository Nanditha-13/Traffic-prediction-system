"""
Quick ML Model Check
Fast verification that all models are working
"""

import pandas as pd
import numpy as np
from datetime import datetime
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def quick_model_check():
    """Quick check of all ML models"""
    print("🔍 QUICK ML MODEL CHECK")
    print("="*40)
    
    results = {
        'models_imported': False,
        'prediction_model': False,
        'future_predictor': False,
        'junction_predictor': False,
        'predictions_working': False
    }
    
    # 1. Test model imports
    print("1. Testing model imports...")
    try:
        from models import TrafficPredictionModel, FutureTrafficPredictor, JunctionTrafficPredictor
        results['models_imported'] = True
        print("   ✅ Models imported successfully")
    except Exception as e:
        print(f"   ❌ Import failed: {e}")
        return results
    
    # 2. Test TrafficPredictionModel
    print("2. Testing TrafficPredictionModel...")
    try:
        prediction_model = TrafficPredictionModel(data_dir="data", results_dir="results")
        results['prediction_model'] = True
        print(f"   ✅ Initialized - Trained: {prediction_model.is_trained}")
    except Exception as e:
        print(f"   ❌ Initialization failed: {e}")
    
    # 3. Test FutureTrafficPredictor
    print("3. Testing FutureTrafficPredictor...")
    try:
        future_predictor = FutureTrafficPredictor(data_dir="data")
        results['future_predictor'] = True
        print(f"   ✅ Initialized - Trained: {future_predictor.is_trained}")
    except Exception as e:
        print(f"   ❌ Initialization failed: {e}")
    
    # 4. Test JunctionTrafficPredictor
    print("4. Testing JunctionTrafficPredictor...")
    try:
        junction_predictor = JunctionTrafficPredictor(data_dir="data")
        results['junction_predictor'] = True
        print(f"   ✅ Initialized - Data: {len(junction_predictor.junction_data)}")
    except Exception as e:
        print(f"   ❌ Initialization failed: {e}")
    
    # 5. Test predictions
    print("5. Testing predictions...")
    try:
        if results['prediction_model']:
            # Test ML prediction
            features = np.array([[
                np.sin(2 * np.pi * 8 / 24),  # sin_hour
                np.cos(2 * np.pi * 8 / 24),  # cos_hour
                np.sin(2 * np.pi * 3 / 7),   # sin_day
                np.cos(2 * np.pi * 3 / 7),   # cos_day
                1,  # morning_rush
                0,  # evening_rush
                0.5,  # traffic_intensity
                100.0,  # lag_pcu
                0.0,    # lag_flow
                95.0,   # rolling_pcu
                0.0     # rolling_flow
            ]])
            
            ml_pred = prediction_model.predict(features)
            print(f"   ✅ ML Prediction: {ml_pred[0]:.1f} PCU")
            
            # Test future prediction
            if results['future_predictor']:
                future_pred = future_predictor.predict_future_traffic(
                    "bellandur", "marthahalli", datetime(2024, 1, 1), 8, "ML"
                )
                print(f"   ✅ Future Prediction: {future_pred['traffic_volume']:.1f} PCU")
            
            # Test junction prediction
            if results['junction_predictor']:
                junction_pred = junction_predictor.predict_junction_traffic(
                    "bellandur", "marthahalli", 8, False
                )
                print(f"   ✅ Junction Prediction: {junction_pred['traffic_volume']:.1f} PCU")
            
            results['predictions_working'] = True
        else:
            print("   ❌ Cannot test predictions - model not available")
    except Exception as e:
        print(f"   ❌ Prediction test failed: {e}")
    
    # Summary
    print("\n📊 QUICK CHECK SUMMARY:")
    passed = sum(results.values())
    total = len(results)
    
    print(f"   - Models Imported: {'✅' if results['models_imported'] else '❌'}")
    print(f"   - Prediction Model: {'✅' if results['prediction_model'] else '❌'}")
    print(f"   - Future Predictor: {'✅' if results['future_predictor'] else '❌'}")
    print(f"   - Junction Predictor: {'✅' if results['junction_predictor'] else '❌'}")
    print(f"   - Predictions Working: {'✅' if results['predictions_working'] else '❌'}")
    
    print(f"\n🎯 RESULT: {passed}/{total} checks passed")
    
    if passed == total:
        print("🎉 ALL MODELS WORKING CORRECTLY!")
    elif passed >= total * 0.8:
        print("⚠️  MOSTLY WORKING - Minor issues detected")
    else:
        print("❌ MAJOR ISSUES DETECTED - Review required")
    
    return results

if __name__ == "__main__":
    quick_model_check()
