"""
Test script to verify that the fixed ML models give proper growth predictions
"""

import pandas as pd
import numpy as np
from datetime import datetime
from models import TrafficPredictionModel, FutureTrafficPredictor, JunctionTrafficPredictor
from integrated_predictor import IntegratedTrafficPredictor

def test_model_predictions():
    """Test that models give proper growth from 2013 baseline"""
    
    print("🧪 TESTING FIXED ML MODELS")
    print("="*60)
    
    # Test route and hour
    origin = "bellandur"
    destination = "devarabisahalli"
    hour = 8  # 8:00 AM
    
    # Expected 2013 baseline (from CSV)
    expected_2013 = 303  # PCU from CSV file
    
    print(f"Testing route: {origin} → {destination}")
    print(f"Testing hour: {hour}:00")
    print(f"Expected 2013 baseline: {expected_2013} PCU")
    print()
    
    # Test years
    test_years = [2013, 2023, 2033, 2043, 2053]
    
    # Initialize models
    print("Initializing models...")
    try:
        future_predictor = FutureTrafficPredictor(data_dir="data")
        junction_predictor = JunctionTrafficPredictor(data_dir="data")
        integrated_predictor = IntegratedTrafficPredictor(data_dir="data")
        print("✅ All models initialized successfully!")
    except Exception as e:
        print(f"❌ Error initializing models: {e}")
        return
    
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    
    results = {}
    
    for year in test_years:
        print(f"\n📅 Testing {year}:")
        
        # Test FutureTrafficPredictor
        try:
            future_date = datetime(year, 8, 29)
            future_result = future_predictor.predict_future_traffic(
                origin, destination, future_date, hour, "ML"
            )
            if future_result:
                print(f"  FutureTrafficPredictor: {future_result['traffic_volume']:.1f} PCU")
                results[f'{year}_future'] = future_result['traffic_volume']
            else:
                print(f"  FutureTrafficPredictor: Failed")
        except Exception as e:
            print(f"  FutureTrafficPredictor: Error - {e}")
        
        # Test JunctionTrafficPredictor
        try:
            is_weekend = False
            junction_result = junction_predictor.predict_junction_traffic(
                origin, destination, hour, is_weekend
            )
            if junction_result:
                print(f"  JunctionTrafficPredictor: {junction_result['traffic_volume']:.1f} PCU")
                results[f'{year}_junction'] = junction_result['traffic_volume']
            else:
                print(f"  JunctionTrafficPredictor: Failed")
        except Exception as e:
            print(f"  JunctionTrafficPredictor: Error - {e}")
        
        # Test IntegratedTrafficPredictor
        try:
            integrated_result = integrated_predictor.predict_traffic_comprehensive(
                origin, destination, 
                f"{year}-08-29", 
                f"{hour:02d}:00",
                method="auto"
            )
            if integrated_result:
                print(f"  IntegratedTrafficPredictor: {integrated_result['traffic_volume']:.1f} PCU")
                results[f'{year}_integrated'] = integrated_result['traffic_volume']
            else:
                print(f"  IntegratedTrafficPredictor: Failed")
        except Exception as e:
            print(f"  IntegratedTrafficPredictor: Error - {e}")
    
    # Analyze results
    print("\n" + "="*60)
    print("GROWTH ANALYSIS")
    print("="*60)
    
    # Check if predictions show proper growth
    for year in test_years:
        if year == 2013:
            continue
            
        year_key = f'{year}_integrated'
        if year_key in results:
            current_prediction = results[year_key]
            prev_year = year - 10
            prev_key = f'{prev_year}_integrated'
            
            if prev_key in results:
                prev_prediction = results[prev_key]
                growth = ((current_prediction - prev_prediction) / prev_prediction) * 100
                print(f"{prev_year} → {year}: {prev_prediction:.1f} → {current_prediction:.1f} PCU ({growth:+.1f}% growth)")
            else:
                print(f"{year}: {current_prediction:.1f} PCU")
    
    # Check if 2023 > 2013
    if '2013_integrated' in results and '2023_integrated' in results:
        if results['2023_integrated'] > results['2013_integrated']:
            print(f"\n✅ SUCCESS: 2023 ({results['2023_integrated']:.1f}) > 2013 ({results['2013_integrated']:.1f})")
        else:
            print(f"\n❌ FAILURE: 2023 ({results['2023_integrated']:.1f}) <= 2013 ({results['2013_integrated']:.1f})")
    
    print("\n" + "="*60)
    print("TEST COMPLETE")
    print("="*60)

if __name__ == "__main__":
    test_model_predictions()
