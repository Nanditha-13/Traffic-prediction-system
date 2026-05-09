"""
AQI Calculator Module
Calculates Air Quality Index based on traffic vehicle composition
"""

import json
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional

class AQICalculator:
    """Calculate AQI based on vehicle composition from traffic predictions"""
    
    def __init__(self):
        # AQI impact factors per vehicle per km (from your images)
        self.vehicle_aqi_factors = {
            'cars_vans_jeeps': 0.0035,
            'two_wheelers': 0.00093,
            'auto_rickshaws': 0.0046,
            'lcv': 0.0116,
            'mini_bus': 0.0139,
            '2_axle': 0.0231,
            '3_axle': 0.0347,
            'multi_axle': 0.0347,  # Same as 3_axle
            'tractor': 0.0347      # Same as 3_axle
        }
        
        # Base AQI levels for different times of day
        self.base_aqi_levels = {
            'morning_rush': 45,    # 7-9 AM
            'mid_morning': 40,     # 9-11 AM
            'afternoon': 38,       # 11 AM-2 PM
            'evening_rush': 50,    # 5-7 PM
            'night': 35,           # 10 PM-6 AM
            'late_night': 32       # 11 PM-5 AM
        }
        
        # Junction distances (approximate in km) - you may need to adjust these
        self.junction_distances = {
            'bellandur_to_marthahalli': 8.5,
            'bellandur_to_devarabisahalli': 12.2,
            'bellandur_to_shobha_iris': 6.8,
            'marthahalli_to_intel': 4.2,
            'marthahalli_to_shobha_iris': 5.5,
            'marthahalli_to_devarabisahalli': 7.8,
            'external_to_devarabisahalli': 15.0,
            'external_to_shobha_iris': 8.5,
            'devarabisahalli_to_external': 15.0,
            'shobha_iris_to_external': 8.5
        }
        
        # Reverse routes (bidirectional)
        self._add_reverse_routes()
    
    def _add_reverse_routes(self):
        """Add reverse routes with same distances"""
        reverse_routes = {}
        for route, distance in self.junction_distances.items():
            origin, destination = route.split('_to_')
            reverse_route = f"{destination}_to_{origin}"
            reverse_routes[reverse_route] = distance
        self.junction_distances.update(reverse_routes)
    
    def get_time_category(self, time_str: str) -> str:
        """Categorize time into traffic patterns"""
        try:
            hour = int(time_str.split(':')[0])
            if 7 <= hour < 9:
                return 'morning_rush'
            elif 9 <= hour < 11:
                return 'mid_morning'
            elif 11 <= hour < 14:
                return 'afternoon'
            elif 17 <= hour < 19:
                return 'evening_rush'
            elif 22 <= hour < 24 or 0 <= hour < 6:
                return 'late_night'
            else:
                return 'night'
        except:
            return 'afternoon'  # default
    
    def calculate_aqi_impact(self, vehicle_composition: Dict, route: str, time_str: str) -> Dict:
        """
        Calculate AQI impact based on vehicle composition
        
        Args:
            vehicle_composition: Dict with vehicle counts from traffic prediction
            route: Junction pair (e.g., 'bellandur_to_marthahalli')
            time_str: Time in format 'HH:MM'
        
        Returns:
            Dict with AQI calculations and recommendations
        """
        try:
            # Get route distance
            distance = self.junction_distances.get(route, 10.0)  # default 10km
            
            # Get time category for base AQI
            time_category = self.get_time_category(time_str)
            base_aqi = self.base_aqi_levels[time_category]
            
            # Calculate AQI impact from vehicles
            total_aqi_impact = 0
            vehicle_impacts = {}
            
            for vehicle_type, count in vehicle_composition.items():
                if vehicle_type in self.vehicle_aqi_factors and count > 0:
                    factor = self.vehicle_aqi_factors[vehicle_type]
                    impact = count * factor * distance
                    vehicle_impacts[vehicle_type] = {
                        'count': count,
                        'factor': factor,
                        'distance_km': distance,
                        'impact': impact
                    }
                    total_aqi_impact += impact
            
            # Calculate final AQI
            final_aqi = base_aqi + total_aqi_impact
            
            # Determine AQI category and health recommendations
            aqi_category, health_impact, recommendations = self._get_aqi_category(final_aqi)
            
            return {
                'route': route,
                'time': time_str,
                'time_category': time_category,
                'distance_km': distance,
                'base_aqi': base_aqi,
                'vehicle_impact': total_aqi_impact,
                'final_aqi': round(final_aqi, 2),
                'aqi_category': aqi_category,
                'health_impact': health_impact,
                'recommendations': recommendations,
                'vehicle_breakdown': vehicle_impacts,
                'total_vehicles': sum(vehicle_composition.values()),
                'calculation_details': {
                    'formula': 'base_aqi + Σ(vehicle_count × aqi_factor × distance)',
                    'factors_used': self.vehicle_aqi_factors
                }
            }
            
        except Exception as e:
            return {
                'error': f"AQI calculation failed: {str(e)}",
                'route': route,
                'time': time_str
            }
    
    def _get_aqi_category(self, aqi_value: float) -> Tuple[str, str, List[str]]:
        """Get AQI category, health impact, and recommendations"""
        if aqi_value <= 50:
            category = "Good"
            health = "Air quality is satisfactory"
            recommendations = [
                "Ideal for outdoor activities",
                "No health concerns for general population"
            ]
        elif aqi_value <= 100:
            category = "Moderate"
            health = "Acceptable for most people"
            recommendations = [
                "Sensitive individuals may experience minor breathing discomfort",
                "Consider reducing outdoor activities if you have respiratory issues"
            ]
        elif aqi_value <= 150:
            category = "Poor"
            health = "Unhealthy for sensitive groups"
            recommendations = [
                "Children, elderly, and people with respiratory issues should limit outdoor activities",
                "Consider wearing a mask if you must go outside"
            ]
        elif aqi_value <= 200:
            category = "Unhealthy"
            health = "Everyone may experience health effects"
            recommendations = [
                "Avoid outdoor activities",
                "Close windows and use air purifiers",
                "Wear N95 masks if going outside"
            ]
        else:
            category = "Severe"
            health = "Health warnings for entire population"
            recommendations = [
                "Stay indoors as much as possible",
                "Use air purifiers with HEPA filters",
                "Avoid any outdoor activities",
                "Seek medical help if experiencing breathing difficulties"
            ]
        
        return category, health, recommendations
    
    def calculate_route_aqi_comparison(self, routes_data: List[Dict]) -> Dict:
        """
        Compare AQI across multiple routes
        
        Args:
            routes_data: List of route data with vehicle composition
        
        Returns:
            Comparison results with best/worst routes
        """
        route_aqi_results = []
        
        for route_data in routes_data:
            result = self.calculate_aqi_impact(
                route_data['vehicle_composition'],
                route_data['route'],
                route_data['time']
            )
            route_aqi_results.append(result)
        
        # Find best and worst routes
        valid_results = [r for r in route_aqi_results if 'error' not in r]
        
        if not valid_results:
            return {'error': 'No valid AQI calculations'}
        
        best_route = min(valid_results, key=lambda x: x['final_aqi'])
        worst_route = max(valid_results, key=lambda x: x['final_aqi'])
        
        return {
            'comparison_summary': {
                'best_route': {
                    'route': best_route['route'],
                    'aqi': best_route['final_aqi'],
                    'category': best_route['aqi_category']
                },
                'worst_route': {
                    'route': worst_route['route'],
                    'aqi': worst_route['final_aqi'],
                    'category': worst_route['aqi_category']
                },
                'aqi_difference': round(worst_route['final_aqi'] - best_route['final_aqi'], 2)
            },
            'all_routes': route_aqi_results
        }
    
    def get_aqi_trends(self, route: str, time_range: List[str], vehicle_composition: Dict) -> Dict:
        """
        Calculate AQI trends over time for a route
        
        Args:
            route: Junction pair
            time_range: List of time strings
            vehicle_composition: Base vehicle composition
        
        Returns:
            AQI trends over time
        """
        trends = []
        
        for time_str in time_range:
            result = self.calculate_aqi_impact(vehicle_composition, route, time_str)
            if 'error' not in result:
                trends.append({
                    'time': time_str,
                    'aqi': result['final_aqi'],
                    'category': result['aqi_category'],
                    'vehicle_impact': result['vehicle_impact']
                })
        
        return {
            'route': route,
            'trends': trends,
            'summary': {
                'min_aqi': min(trends, key=lambda x: x['aqi'])['aqi'] if trends else 0,
                'max_aqi': max(trends, key=lambda x: x['aqi'])['aqi'] if trends else 0,
                'avg_aqi': sum(t['aqi'] for t in trends) / len(trends) if trends else 0
            }
        }

# Example usage and testing
if __name__ == "__main__":
    calculator = AQICalculator()
    
    # Example vehicle composition (from your traffic prediction output)
    sample_vehicles = {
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
    
    # Test AQI calculation
    result = calculator.calculate_aqi_impact(
        sample_vehicles,
        'bellandur_to_marthahalli',
        '08:00'
    )
    
    print("AQI Calculation Result:")
    print(json.dumps(result, indent=2))
