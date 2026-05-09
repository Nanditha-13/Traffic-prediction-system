"""
Model Diagnostic Tool
Quickly diagnose what's working and what's not in your ML system
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

def check_dependencies():
    """Check if all required packages are installed"""
    print("🔍 CHECKING DEPENDENCIES")
    print("-" * 30)
    
    required_packages = [
        'pandas', 'numpy', 'matplotlib', 'seaborn', 
        'xgboost', 'statsmodels', 'sklearn', 'tensorflow'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️ Missing packages: {', '.join(missing_packages)}")
        print("Install with: pip install " + " ".join(missing_packages))
        return False
    else:
        print("\n✅ All required packages are installed")
        return True

def check_data_files():
    """Check if data files exist"""
    print("\n🔍 CHECKING DATA FILES")
    print("-" * 30)
    
    data_dir = Path("data")
    results_dir = Path("results")
    
    if not data_dir.exists():
        print("❌ 'data' folder not found")
        return False
    
    if not results_dir.exists():
        print("❌ 'results' folder not found")
        return False
    
    # Check CSV files
    csv_files = list(data_dir.glob("*.csv"))
    print(f"✅ Found {len(csv_files)} CSV files in data/")
    
    # Check processed files
    processed_files = list(results_dir.glob("*_processed.csv"))
    print(f"✅ Found {len(processed_files)} processed CSV files in results/")
    
    # Check model files
    model_files = list(results_dir.glob("*.pkl")) + list(results_dir.glob("*.h5"))
    print(f"✅ Found {len(model_files)} model files in results/")
    
    return True

def check_model_files():
    """Check if model files exist and are valid"""
    print("\n🔍 CHECKING MODEL FILES")
    print("-" * 30)
    
    results_dir = Path("results")
    
    # Check for specific model files
    model_files = {
        'XGBoost Scaler': 'traffic_models_scalers.pkl',
        'Target Scaler': 'traffic_models_target_scaler.pkl',
        'CNN-LSTM Model': 'traffic_models_cnn_lstm.h5',
        'CNN-LSTM Scaler': 'traffic_models_cnn_lstm_scaler.pkl',
        'Route Statistics': 'route_statistics.json'
    }
    
    for model_name, filename in model_files.items():
        file_path = results_dir / filename
        if file_path.exists():
            print(f"✅ {model_name}: {filename}")
        else:
            print(f"❌ {model_name}: {filename} - MISSING")
    
    return True

def check_imports():
    """Check if all imports work"""
    print("\n🔍 CHECKING IMPORTS")
    print("-" * 30)
    
    try:
        from models import TrafficPredictionModel, FutureTrafficPredictor, JunctionTrafficPredictor
        print("✅ models.py imports successful")
        return True
    except ImportError as e:
        print(f"❌ models.py import failed: {e}")
        return False
    except Exception as e:
        print(f"❌ models.py error: {e}")
        return False

def check_model_initialization():
    """Check if models can be initialized"""
    print("\n🔍 CHECKING MODEL INITIALIZATION")
    print("-" * 30)
    
    try:
        from models import TrafficPredictionModel, FutureTrafficPredictor, JunctionTrafficPredictor
        
        # Test TrafficPredictionModel
        print("Testing TrafficPredictionModel...")
        prediction_model = TrafficPredictionModel(data_dir="data", results_dir="results")
        print(f"✅ TrafficPredictionModel initialized - Trained: {prediction_model.is_trained}")
        
        # Test FutureTrafficPredictor
        print("Testing FutureTrafficPredictor...")
        future_predictor = FutureTrafficPredictor(data_dir="data")
        print(f"✅ FutureTrafficPredictor initialized - Trained: {future_predictor.is_trained}")
        
        # Test JunctionTrafficPredictor
        print("Testing JunctionTrafficPredictor...")
        junction_predictor = JunctionTrafficPredictor(data_dir="data")
        print(f"✅ JunctionTrafficPredictor initialized - Data: {len(junction_predictor.junction_data)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Model initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def check_predictions():
    """Check if predictions work"""
    print("\n🔍 CHECKING PREDICTIONS")
    print("-" * 30)
    
    try:
        from models import TrafficPredictionModel
        
        prediction_model = TrafficPredictionModel(data_dir="data", results_dir="results")
        
        if not prediction_model.is_trained:
            print("❌ Prediction model not trained")
            return False
        
        # Test prediction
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
        
        prediction = prediction_model.predict(features)
        print(f"✅ Prediction successful: {prediction[0]:.1f} PCU")
        
        return True
        
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        return False

def main():
    """Main diagnostic function"""
    print("🔧 ML MODEL DIAGNOSTIC TOOL")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not Path("data").exists() or not Path("results").exists():
        print("❌ ERROR: Please run this script from your project directory")
        print("   (The directory containing 'data' and 'results' folders)")
        return False
    
    # Run all checks
    checks = [
        ("Dependencies", check_dependencies),
        ("Data Files", check_data_files),
        ("Model Files", check_model_files),
        ("Imports", check_imports),
        ("Model Initialization", check_model_initialization),
        ("Predictions", check_predictions)
    ]
    
    results = {}
    
    for check_name, check_func in checks:
        try:
            results[check_name] = check_func()
        except Exception as e:
            print(f"❌ {check_name} check failed with error: {e}")
            results[check_name] = False
    
    # Summary
    print("\n" + "=" * 50)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 50)
    
    passed = sum(results.values())
    total = len(results)
    
    for check_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} {check_name}")
    
    print(f"\n🎯 OVERALL: {passed}/{total} checks passed")
    
    if passed == total:
        print("\n🎉 ALL SYSTEMS WORKING! Your ML models are ready to use!")
        print("\n📈 NEXT STEPS:")
        print("   1. Run 'python test_all_models.py' for comprehensive testing")
        print("   2. Run 'python ml_prediction_graphs.py' to generate graphs")
        print("   3. Use your models in the main app")
    elif passed >= total * 0.8:
        print("\n⚠️ MOSTLY WORKING - Minor issues detected")
        print("   Review the failed checks above and fix them")
    else:
        print("\n❌ MAJOR ISSUES DETECTED - System needs attention")
        print("   Please fix the failed checks before using the models")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    
    if not success:
        print("\n💡 TROUBLESHOOTING TIPS:")
        print("   1. Make sure you're in the correct project directory")
        print("   2. Install missing packages with: pip install package_name")
        print("   3. Check if all CSV files are in the 'data' folder")
        print("   4. Verify that 'models.py' exists and is correct")
        print("   5. Run 'python test_all_models.py' for detailed testing")
