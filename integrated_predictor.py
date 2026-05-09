"""
Integrated Traffic Predictor - Combines existing system with advanced ML models
Provides seamless integration with your current app.py
"""

from advanced_traffic_predictor import AdvancedTrafficPredictor
from new_junction_predictor import NewJunctionTrafficPredictor
from enhanced_lane_processor import EnhancedLaneProcessor
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class IntegratedTrafficPredictor:
    """Integrated predictor that combines all prediction methods"""
    
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        
        # Initialize all predictors
        self.advanced_predictor = AdvancedTrafficPredictor(data_dir)
        self.junction_predictor = NewJunctionTrafficPredictor(data_dir)
        self.lane_processor = EnhancedLaneProcessor(data_dir)
        
        # Try to load pre-trained models
        self.models_loaded = self.advanced_predictor.load_models()
        
        # If no models exist, train them
        if not self.models_loaded:
            logger.info("No pre-trained models found. Training new models...")
            self.advanced_predictor.train_xgboost_model()
            self.advanced_predictor.train_sarima_model()
            self.advanced_predictor.save_models()
            self.models_loaded = True
    
    def predict_traffic_comprehensive(self, origin, destination, date_str, time_str, method="auto"):
        """
        Comprehensive traffic prediction with multiple methods
        
        Args:
            origin: Starting junction
            destination: Ending junction  
            date_str: Date in YYYY-MM-DD format
            time_str: Time in HH:MM format
            method: "auto", "advanced", "junction", "lane", or "historical"
        
        Returns:
            Prediction result with method used and confidence
        """
        try:
            # Parse inputs
            future_date = datetime.strptime(date_str, '%Y-%m-%d')
            hour = int(time_str.split(':')[0])
            is_weekend = future_date.weekday() >= 5
            
            # Determine best method if auto
            if method == "auto":
                method = self._select_best_method(origin, destination, date_str)
            
            # Get prediction based on selected method
            if method == "advanced" and self.models_loaded:
                result = self._get_advanced_prediction(origin, destination, date_str, hour)
                result['method_used'] = 'XGBoost + SARIMA Hybrid'
                result['confidence'] = 'High'
                
            elif method == "junction":
                result = self.junction_predictor.predict_traffic(origin, destination, hour, is_weekend)
                result['method_used'] = 'Junction Pattern Matching'
                result['confidence'] = 'Medium'
                
            elif method == "lane":
                lane_result = self.lane_processor.get_lane_prediction(origin, destination, "ML", date_str, time_str)
                if lane_result['success']:
                    result = lane_result['prediction']
                    result['method_used'] = 'Lane-Specific Historical Data'
                    result['confidence'] = 'High'
                else:
                    # Fallback to junction method
                    result = self.junction_predictor.predict_traffic(origin, destination, hour, is_weekend)
                    result['method_used'] = 'Junction Pattern Matching (Fallback)'
                    result['confidence'] = 'Medium'
                    
            else:  # historical or fallback
                result = self.junction_predictor.predict_traffic(origin, destination, hour, is_weekend)
                result['method_used'] = 'Historical Pattern Matching'
                result['confidence'] = 'Medium'
            
            # Add common fields
            result['prediction_date'] = date_str
            result['prediction_time'] = time_str
            result['is_weekend'] = is_weekend
            
            return result
            
        except Exception as e:
            logger.error(f"Error in comprehensive prediction: {e}")
            # Return fallback prediction
            return self.junction_predictor.predict_traffic(origin, destination, hour, is_weekend)
    
    def _select_best_method(self, origin, destination, date_str):
        """Select the best prediction method based on available data"""
        try:
            # Check if we have specific lane data for this date
            future_date = datetime.strptime(date_str, '%Y-%m-%d')
            
            # For 2013 dates, use lane-specific data
            if future_date.year == 2013:
                return "lane"
            
            # For future dates, use advanced ML models
            elif self.models_loaded:
                return "advanced"
            
            # Fallback to junction matching
            else:
                return "junction"
                
        except:
            return "junction"  # Safe fallback
    
    def _get_advanced_prediction(self, origin, destination, date_str, hour):
        """Get prediction using advanced ML models"""
        try:
            # Try different lane types
            lane_types = ['ML', 'SL', 'SL_RHS', 'SL_LHS']
            
            for lane_type in lane_types:
                result = self.advanced_predictor.predict_traffic(
                    origin, destination, date_str, hour, lane_type
                )
                if result:
                    return result
            
            # If no lane-specific prediction works, use ML as default
            return self.advanced_predictor.predict_traffic(
                origin, destination, date_str, hour, 'ML'
            )
            
        except Exception as e:
            logger.error(f"Advanced prediction failed: {e}")
            return None
    
    def get_prediction_comparison(self, origin, destination, date_str, time_str):
        """Get predictions from all methods for comparison"""
        try:
            hour = int(time_str.split(':')[0])
            is_weekend = datetime.strptime(date_str, '%Y-%m-%d').weekday() >= 5
            
            results = {}
            
            # Get advanced prediction
            if self.models_loaded:
                advanced_result = self._get_advanced_prediction(origin, destination, date_str, hour)
                if advanced_result:
                    results['advanced'] = {
                        'traffic_volume': advanced_result['traffic_volume'],
                        'traffic_level': advanced_result['traffic_level'],
                        'method': 'XGBoost + SARIMA'
                    }
            
            # Get junction prediction
            junction_result = self.junction_predictor.predict_traffic(origin, destination, hour, is_weekend)
            results['junction'] = {
                'traffic_volume': junction_result['traffic_volume'],
                'traffic_level': junction_result['traffic_level'],
                'method': 'Historical Pattern Matching'
            }
            
            # Get lane prediction
            lane_result = self.lane_processor.get_lane_prediction(origin, destination, "ML", date_str, time_str)
            if lane_result['success']:
                results['lane'] = {
                    'traffic_volume': lane_result['prediction']['traffic_volume'],
                    'traffic_level': lane_result['prediction']['traffic_level'],
                    'method': 'Lane-Specific Data'
                }
            
            return {
                'route': f"{origin} to {destination}",
                'date': date_str,
                'time': time_str,
                'comparison': results
            }
            
        except Exception as e:
            logger.error(f"Error in prediction comparison: {e}")
            return None
    
    def retrain_models(self):
        """Retrain the advanced ML models with latest data"""
        try:
            logger.info("Retraining advanced models...")
            
            # Reload data
            self.advanced_predictor.load_and_preprocess_data()
            
            # Retrain models
            xgb_success = self.advanced_predictor.train_xgboost_model()
            sarima_success = self.advanced_predictor.train_sarima_model()
            
            if xgb_success and sarima_success:
                self.advanced_predictor.save_models()
                logger.info("Models retrained successfully")
                return True
            else:
                logger.error("Model retraining failed")
                return False
                
        except Exception as e:
            logger.error(f"Error retraining models: {e}")
            return False

# Integration function for your existing app.py
def get_integrated_prediction(origin, destination, date_str, time_str):
    """
    Drop-in replacement for your existing prediction function
    This can be directly used in your app.py
    """
    try:
        # Initialize integrated predictor (will load models if available)
        predictor = IntegratedTrafficPredictor()
        
        # Get comprehensive prediction
        result = predictor.predict_traffic_comprehensive(
            origin, destination, date_str, time_str, method="auto"
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Error in integrated prediction: {e}")
        return None

# Test the integrated predictor
if __name__ == "__main__":
    print("=== Testing Integrated Traffic Predictor ===")
    
    # Initialize predictor
    predictor = IntegratedTrafficPredictor()
    
    # Test comprehensive prediction
    print("\n1. Testing comprehensive prediction:")
    result = predictor.predict_traffic_comprehensive(
        origin="marthahalli",
        destination="intel",
        date_str="2025-06-15",
        time_str="08:00"
    )
    
    if result:
        print(f"Route: {result['route']}")
        print(f"Traffic Volume: {result['traffic_volume']} PCU")
        print(f"Traffic Level: {result['traffic_level']}")
        print(f"Method Used: {result['method_used']}")
        print(f"Confidence: {result['confidence']}")
    
    # Test prediction comparison
    print("\n2. Testing prediction comparison:")
    comparison = predictor.get_prediction_comparison(
        origin="marthahalli",
        destination="intel", 
        date_str="2025-06-15",
        time_str="08:00"
    )
    
    if comparison:
        print(f"Route: {comparison['route']}")
        for method, data in comparison['comparison'].items():
            print(f"  {method.upper()}: {data['traffic_volume']} PCU ({data['traffic_level']}) - {data['method']}")
