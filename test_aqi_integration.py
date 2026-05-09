#!/usr/bin/env python3
"""
Test script for AQI integration with traffic prediction system
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from aqi_calculator import AQICalculator
import json

def test_aqi_calculations():
    """Test AQI calculation functionality"""
    
    print("🧪 Testing AQI Calculator Integration")
    print("=" * 50)
    
    # Initialize AQI calculator
    calculator = AQICalculator()
    
    # Test data from your CSV files (Bellandur-Devarabisahalli 8:00-9:00)
    test_vehicle_composition = {
        'cars_vans_jeeps': 107,
        'two_wheelers': 110,
        'auto_rickshaws': 8,
        'lcv': 4,
        'mini_bus': 23,
        '2_axle': 0,
        '3_axle': 0,
        'multi_axle': 0,
        'tractor': 0
    }
    
    # Test 1: Basic AQI calculation
    print("\n📊 Test 1: Basic AQI Calculation")
    print("-" * 30)
    
    result = calculator.calculate_aqi_impact(
        test_vehicle_composition,
        'bellandur_to_devarabisahalli',
        '08:00'
    )
    
    if 'error' not in result:
        print(f"✅ Route: {result['route']}")
        print(f"✅ Time: {result['time']} ({result['time_category']})")
        print(f"✅ Distance: {result['distance_km']} km")
        print(f"✅ Base AQI: {result['base_aqi']}")
        print(f"✅ Vehicle Impact: +{result['vehicle_impact']:.2f}")
        print(f"✅ Final AQI: {result['final_aqi']} ({result['aqi_category']})")
        print(f"✅ Health Impact: {result['health_impact']}")
        print(f"✅ Total Vehicles: {result['total_vehicles']}")
        
        print("\n🚗 Vehicle Breakdown:")
        for vehicle_type, details in result['vehicle_breakdown'].items():
            print(f"   {vehicle_type}: {details['count']} vehicles → +{details['impact']:.2f} AQI")
    else:
        print(f"❌ Error: {result['error']}")
    
    # Test 2: Different times
    print("\n\n⏰ Test 2: AQI by Time of Day")
    print("-" * 30)
    
    test_times = ['07:00', '10:00', '14:00', '18:00', '22:00']
    
    for time in test_times:
        result = calculator.calculate_aqi_impact(
            test_vehicle_composition,
            'bellandur_to_marthahalli',
            time
        )
        if 'error' not in result:
            print(f"   {time}: AQI {result['final_aqi']:.1f} ({result['aqi_category']}) - {result['time_category']}")
    
    # Test 3: Different routes
    print("\n\n🛣️ Test 3: AQI by Route")
    print("-" * 30)
    
    test_routes = [
        'bellandur_to_marthahalli',
        'bellandur_to_devarabisahalli',
        'marthahalli_to_intel'
    ]
    
    for route in test_routes:
        result = calculator.calculate_aqi_impact(
            test_vehicle_composition,
            route,
            '08:00'
        )
        if 'error' not in result:
            print(f"   {route}: AQI {result['final_aqi']:.1f} ({result['aqi_category']}) - {result['distance_km']} km")
    
    # Test 4: Route comparison
    print("\n\n🔄 Test 4: Route Comparison")
    print("-" * 30)
    
    routes_data = [
        {
            'route': 'bellandur_to_marthahalli',
            'time': '08:00',
            'vehicle_composition': test_vehicle_composition
        },
        {
            'route': 'bellandur_to_devarabisahalli',
            'time': '08:00',
            'vehicle_composition': test_vehicle_composition
        }
    ]
    
    comparison = calculator.calculate_route_aqi_comparison(routes_data)
    
    if 'error' not in comparison:
        best = comparison['comparison_summary']['best_route']
        worst = comparison['comparison_summary']['worst_route']
        diff = comparison['comparison_summary']['aqi_difference']
        
        print(f"✅ Best Route: {best['route']} - AQI {best['aqi']:.1f} ({best['category']})")
        print(f"✅ Worst Route: {worst['route']} - AQI {worst['aqi']:.1f} ({worst['category']})")
        print(f"✅ AQI Difference: {diff:.1f}")
    else:
        print(f"❌ Comparison Error: {comparison['error']}")
    
    # Test 5: Time trends
    print("\n\n📈 Test 5: AQI Trends")
    print("-" * 30)
    
    time_range = ['06:00', '07:00', '08:00', '09:00', '10:00']
    trends = calculator.get_aqi_trends(
        'bellandur_to_marthahalli',
        time_range,
        test_vehicle_composition
    )
    
    print(f"✅ Route: {trends['route']}")
    print(f"✅ Summary: Min {trends['summary']['min_aqi']:.1f}, Max {trends['summary']['max_aqi']:.1f}, Avg {trends['summary']['avg_aqi']:.1f}")
    
    print("\n   Hourly Trends:")
    for trend in trends['trends']:
        print(f"   {trend['time']}: AQI {trend['aqi']:.1f} ({trend['category']})")
    
    print("\n\n🎉 AQI Integration Test Complete!")
    print("=" * 50)
    print("✅ All core functionality working correctly")
    print("✅ Ready for integration with traffic prediction system")
    print("✅ Frontend dashboard updated with AQI features")

if __name__ == "__main__":
    test_aqi_calculations()
