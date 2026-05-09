"""
CURRENT MODEL GRAPHS: Using ONLY Your Current Model Logic
No modifications, no growth factors, just your actual predictions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (15, 8)
plt.rcParams['font.size'] = 12

class CurrentModelSystem:
    """Uses ONLY your current model logic - no modifications"""
    
    def __init__(self, data_dir="data", results_dir="results"):
        self.data_dir = Path(data_dir)
        self.results_dir = Path(results_dir)
        self.empirical_stats = None
        self.ml_models_available = False  # Your system has this as False
        
    def load_empirical_stats(self):
        """Load your current EMPIRICAL_STATS exactly as your system does"""
        print("Loading your current EMPIRICAL_STATS...")
        
        # Load your processed CSV files (exactly as your _load_empirical_stats function)
        processed_files = list(self.results_dir.glob("*_processed.csv"))
        if not processed_files:
            print("No processed CSVs found in results directory")
            return False
        
        frames = []
        for f in processed_files:
            try:
                df = pd.read_csv(f, on_bad_lines='skip')
                frames.append(df)
            except Exception as e:
                print(f"Failed reading {f}: {e}")
        
        if not frames:
            return False
        
        df = pd.concat(frames, ignore_index=True)
        
        # Normalize required columns (exactly as your system)
        if 'hour' not in df.columns:
            if 'time' in df.columns:
                df['hour'] = pd.to_datetime(df['time'], errors='coerce').dt.hour
            elif 'timestamp' in df.columns:
                df['hour'] = pd.to_datetime(df['timestamp'], errors='coerce').dt.hour
            elif 'time_slot' in df.columns:
                df['hour'] = df['time_slot'].astype(str).str.extract(r'^(\d{1,2})').astype(float).astype('Int64').fillna(0).astype(int)
            else:
                df['hour'] = 0
        
        if 'day_of_week' not in df.columns:
            if 'date' in df.columns:
                df['day_of_week'] = pd.to_datetime(df['date'], errors='coerce').dt.weekday
            elif 'timestamp' in df.columns:
                df['day_of_week'] = pd.to_datetime(df['timestamp'], errors='coerce').dt.weekday
            else:
                df['day_of_week'] = 0
        
        df['is_weekend'] = df['day_of_week'] >= 5
        
        if 'total_pcu' not in df.columns:
            pcu_cols = [c for c in df.columns if c.endswith('_pcu')]
            if pcu_cols:
                df['total_pcu'] = df[pcu_cols].sum(axis=1)
            else:
                df['total_pcu'] = pd.NA
        
        if 'flow_rate' not in df.columns:
            df['flow_rate'] = pd.NA
        
        # Vehicle columns (exactly as your system)
        vehicle_cols = [
            'Two Wheelers', 'Auto Rickshaws', 'Cars/Vans/Jeeps', 'City Bus',
            'Long Distance Bus', 'Institutional/Company Bus', 'Mini Bus', 'LCV',
            '2 Axle', '3 Axle', 'Multi Axle', 'Tractor', 'Cycles', 'Bullock Cart', 'Animal Drawn / Others'
        ]
        available_vehicle_cols = [c for c in vehicle_cols if c in df.columns]
        if not available_vehicle_cols:
            pcu_cols = [c for c in df.columns if c.endswith('_pcu')]
            available_vehicle_cols = pcu_cols
        
        # Separate weekday and weekend data (exactly as your system)
        weekday_data = df[df['is_weekend'] == False]
        weekend_data = df[df['is_weekend'] == True]
        
        # Calculate weekday stats (exactly as your system)
        weekday_by_hour = {}
        if not weekday_data.empty:
            for hour, hdf in weekday_data.groupby('hour'):
                if pd.isna(hour):
                    continue
                hour_int = int(hour)
                if hour_int < 0 or hour_int > 23:
                    continue
                    
                avg_pcu = float(hdf['total_pcu'].mean()) if len(hdf) else 0.0
                avg_flow = float(hdf['flow_rate'].mean()) if 'flow_rate' in hdf.columns else 0.0
                
                # Calculate vehicle composition (exactly as your system)
                comp = {}
                if available_vehicle_cols:
                    totals = hdf[available_vehicle_cols].sum(numeric_only=True)
                    total_sum = totals.sum()
                    if total_sum and total_sum > 0:
                        for c in available_vehicle_cols:
                            key = c.lower().replace(' ', '_').replace('/', '_').replace('-', '_')
                            comp[key] = round(float(totals[c] / total_sum) * 100.0, 1)
                
                weekday_by_hour[hour_int] = {
                    'avg_pcu': avg_pcu,
                    'avg_flow': avg_flow,
                    'composition_pct': comp
                }
        
        # Calculate weekend stats (exactly as your system)
        weekend_by_hour = {}
        if not weekend_data.empty:
            for hour, hdf in weekend_data.groupby('hour'):
                if pd.isna(hour):
                    continue
                hour_int = int(hour)
                if hour_int < 0 or hour_int > 23:
                    continue
                    
                avg_pcu = float(hdf['total_pcu'].mean()) if len(hdf) else 0.0
                avg_flow = float(hdf['flow_rate'].mean()) if 'flow_rate' in hdf.columns else 0.0
                
                # Calculate vehicle composition (exactly as your system)
                comp = {}
                if available_vehicle_cols:
                    totals = hdf[available_vehicle_cols].sum(numeric_only=True)
                    total_sum = totals.sum()
                    if total_sum and total_sum > 0:
                        for c in available_vehicle_cols:
                            key = c.lower().replace(' ', '_').replace('/', '_').replace('-', '_')
                            comp[key] = round(float(totals[c] / total_sum) * 100.0, 1)
                
                weekend_by_hour[hour_int] = {
                    'avg_pcu': avg_pcu,
                    'avg_flow': avg_flow,
                    'composition_pct': comp
                }
        
        # Set max PCU from actual data (exactly as your system)
        weekday_max_pcu = float(weekday_data['total_pcu'].max()) if not weekday_data.empty else 1000.0
        weekend_max_pcu = float(weekend_data['total_pcu'].max()) if not weekend_data.empty else 1000.0
        
        # Create EMPIRICAL_STATS (exactly as your system)
        self.empirical_stats = {
            'weekday': {
                'by_hour': weekday_by_hour,
                'max_pcu': weekday_max_pcu
            },
            'weekend': {
                'by_hour': weekend_by_hour,
                'max_pcu': weekend_max_pcu
            }
        }
        
        print(f"Loaded your current EMPIRICAL_STATS:")
        print(f"- Weekday hours: {sorted(weekday_by_hour.keys())}")
        print(f"- Weekend hours: {sorted(weekend_by_hour.keys())}")
        print(f"- Weekday max PCU: {weekday_max_pcu}")
        print(f"- Weekend max PCU: {weekend_max_pcu}")
        
        return True
    
    def predict_single_timeslot(self, origin, destination, when):
        """Your current _predict_single_timeslot function - NO MODIFICATIONS"""
        
        if not self.empirical_stats:
            return None
        
        hour = when.hour
        day_of_week = when.weekday()
        is_weekend = day_of_week >= 5
        
        # Build data-driven feature values from empirical stats (your current logic)
        try:
            day_key = 'weekend' if is_weekend else 'weekday'
            by_hour = self.empirical_stats.get(day_key, {}).get('by_hour', {})
            stats = by_hour.get(hour)
            if not stats:
                # fallback to nearest hour if missing
                closest = min(by_hour.keys(), key=lambda h: abs(h - hour)) if by_hour else None
                stats = by_hour.get(closest) if closest is not None else {'avg_pcu': 0.0, 'avg_flow': 0.0}
            avg_pcu = float(stats.get('avg_pcu', 0.0))
            avg_flow = float(stats.get('avg_flow', 0.0))
            
            lag_pcu = avg_pcu * 0.9
            lag_flow = avg_flow * 0.9
            rolling_pcu = avg_pcu * 0.95
            rolling_flow = avg_flow * 0.95
            max_pcu = float(self.empirical_stats.get(day_key, {}).get('max_pcu', 560 if not is_weekend else 3800))
            traffic_intensity = avg_pcu / max_pcu if max_pcu > 0 else 0.5
        except Exception:
            avg_pcu = 0
            avg_flow = 0
            lag_pcu = 0
            lag_flow = 0
            rolling_pcu = 0
            rolling_flow = 0
            traffic_intensity = 0.0
        
        # Your current feature engineering
        features = np.array([
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            np.sin(2 * np.pi * day_of_week / 7),
            np.cos(2 * np.pi * day_of_week / 7),
            1 if 8 <= hour <= 10 else 0,
            1 if 17 <= hour <= 19 else 0,
            traffic_intensity,
            lag_pcu,
            lag_flow,
            rolling_pcu,
            rolling_flow
        ]).reshape(1, -1)
        
        # Your current prediction logic - NO MODIFICATIONS
        try:
            if self.ml_models_available and hasattr(self, 'prediction_model') and self.prediction_model.ensemble:
                pred = self.prediction_model.predict(features)
                prediction = float(pred[0]) if isinstance(pred, (np.ndarray, list, tuple)) else float(pred)
            else:
                # Use empirical data directly when ML models not available (YOUR CURRENT LOGIC)
                prediction = avg_pcu
        except Exception:
            # Your current fallback logic
            if is_weekend:
                if 8 <= hour <= 11:
                    prediction = 3800
                elif 14 <= hour <= 20:
                    prediction = 3200
                elif 22 <= hour or hour <= 6:
                    prediction = 650
                else:
                    prediction = 2500
            else:
                if 8 <= hour <= 11:
                    prediction = 850
                elif 17 <= hour <= 20:
                    prediction = 900
                elif 22 <= hour or hour <= 6:
                    prediction = 225
                else:
                    prediction = 400
        
        # Your current clamping logic
        if is_weekend:
            prediction = max(0.0, min(prediction, self.empirical_stats['weekend'].get('max_pcu', 4000.0)))
        else:
            prediction = max(0.0, min(prediction, self.empirical_stats['weekday'].get('max_pcu', 560.0)))
        
        # Your current traffic level classification
        if is_weekend:
            if prediction <= 1500:
                traffic_level, color = "Low", "green"
            elif prediction <= 2500:
                traffic_level, color = "Medium", "yellow"
            elif prediction <= 3500:
                traffic_level, color = "High", "orange"
            else:
                traffic_level, color = "Severe", "red"
        else:
            if prediction <= 200:
                traffic_level, color = "Low", "green"
            elif prediction <= 400:
                traffic_level, color = "Medium", "yellow"
            elif prediction <= 500:
                traffic_level, color = "High", "orange"
            else:
                traffic_level, color = "Severe", "red"
        
        return {
            'traffic_volume': round(prediction, 2),
            'traffic_level': traffic_level,
            'color': color,
            'hour': hour,
            'day_type': 'weekend' if is_weekend else 'weekday',
            'is_weekend': is_weekend,
            'avg_pcu': avg_pcu,
            'traffic_intensity': traffic_intensity
        }
    
    def generate_current_predictions(self):
        """Generate predictions using ONLY your current model logic"""
        
        print("Generating predictions using ONLY your current model logic...")
        
        # Get available routes from your data
        available_routes = [
            ("bellandur", "marthahalli"),
            ("bellandur", "devarabisahalli"),
            ("marthahalli", "intel"),
            ("marthahalli", "shobha_iris")
        ]
        
        predictions = {}
        
        for origin, destination in available_routes:
            route_key = f"{origin}_to_{destination}"
            route_predictions = {}
            
            # Generate predictions for current day (2013 data)
            for hour in range(24):
                # Weekday prediction
                weekday_datetime = datetime(2013, 8, 29, hour)  # Thursday
                weekday_pred = self.predict_single_timeslot(origin, destination, weekday_datetime)
                
                # Weekend prediction
                weekend_datetime = datetime(2013, 8, 31, hour)  # Saturday
                weekend_pred = self.predict_single_timeslot(origin, destination, weekend_datetime)
                
                route_predictions[hour] = {
                    'weekday': weekday_pred['traffic_volume'] if weekday_pred else 0,
                    'weekend': weekend_pred['traffic_volume'] if weekend_pred else 0,
                    'weekday_level': weekday_pred['traffic_level'] if weekday_pred else 'Low',
                    'weekend_level': weekend_pred['traffic_level'] if weekend_pred else 'Low',
                    'weekday_avg_pcu': weekday_pred['avg_pcu'] if weekday_pred else 0,
                    'weekend_avg_pcu': weekend_pred['avg_pcu'] if weekend_pred else 0
                }
            
            predictions[route_key] = route_predictions
        
        return predictions
    
    def plot_current_predictions(self):
        """Plot predictions using ONLY your current model logic"""
        
        if not self.load_empirical_stats():
            return
        
        # Generate predictions using ONLY your current logic
        predictions = self.generate_current_predictions()
        
        if not predictions:
            print("No predictions generated!")
            return
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(20, 15))
        fig.suptitle('Current Model Predictions: Using ONLY Your Current Model Logic', 
                    fontsize=20, fontweight='bold', y=0.98)
        
        # Plot 1: Historical vs Current Predictions
        print("Generating historical vs current predictions...")
        top_route = list(predictions.keys())[0]
        
        # Get historical data for comparison
        historical_weekday = self.empirical_stats['weekday']['by_hour']
        historical_weekend = self.empirical_stats['weekend']['by_hour']
        
        # Plot historical weekday data
        hours = list(historical_weekday.keys())
        historical_pcu = [historical_weekday[h]['avg_pcu'] for h in hours]
        
        axes[0, 0].plot(hours, historical_pcu, 
                       marker='o', linewidth=3, markersize=6, 
                       color='#2E86AB', label='Historical Data (Weekday)', alpha=0.8)
        
        # Plot current predictions
        hourly_data = predictions[top_route]
        hours = list(hourly_data.keys())
        weekday_pcu = [hourly_data[h]['weekday'] for h in hours]
        
        axes[0, 0].plot(hours, weekday_pcu, 
                       marker='s', linewidth=2, markersize=5, 
                       color='#A23B72', label='Current Model Prediction (Weekday)', alpha=0.8)
        
        axes[0, 0].set_title(f'Historical vs Current Model: {top_route.replace("_", " ").title()}', 
                            fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Hour of Day')
        axes[0, 0].set_ylabel('Traffic Volume (PCU)')
        axes[0, 0].grid(True, alpha=0.3, linestyle='--')
        axes[0, 0].set_xticks(range(0, 24, 2))
        axes[0, 0].set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 2)], rotation=45)
        axes[0, 0].legend()
        
        # Add rush hour backgrounds
        axes[0, 0].axvspan(8, 10, alpha=0.1, color='orange')
        axes[0, 0].axvspan(17, 19, alpha=0.1, color='red')
        
        # Plot 2: Route Comparison
        print("Generating route comparison...")
        route_names = list(predictions.keys())[:4]
        
        for i, route in enumerate(route_names):
            hourly_data = predictions[route]
            hours = list(hourly_data.keys())
            weekday_pcu = [hourly_data[h]['weekday'] for h in hours]
            
            axes[0, 1].plot(hours, weekday_pcu, 
                           marker='o', linewidth=2, markersize=4, 
                           label=route.replace('_', ' ').title(), alpha=0.8)
        
        axes[0, 1].set_title('Route Comparison: Current Model Predictions (Weekday)', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Hour of Day')
        axes[0, 1].set_ylabel('Traffic Volume (PCU)')
        axes[0, 1].grid(True, alpha=0.3, linestyle='--')
        axes[0, 1].set_xticks(range(0, 24, 2))
        axes[0, 1].set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 2)], rotation=45)
        axes[0, 1].legend()
        
        # Add rush hour backgrounds
        axes[0, 1].axvspan(8, 10, alpha=0.1, color='orange')
        axes[0, 1].axvspan(17, 19, alpha=0.1, color='red')
        
        # Plot 3: Weekday vs Weekend Current Predictions
        print("Generating weekday vs weekend current predictions...")
        if top_route in predictions:
            hourly_data = predictions[top_route]
            hours = list(hourly_data.keys())
            weekday_pcu = [hourly_data[h]['weekday'] for h in hours]
            weekend_pcu = [hourly_data[h]['weekend'] for h in hours]
            
            axes[1, 0].plot(hours, weekday_pcu, 
                           marker='o', linewidth=3, markersize=6, 
                           color='#2E86AB', label='Current Model Weekday', alpha=0.8)
            
            axes[1, 0].plot(hours, weekend_pcu, 
                           marker='s', linewidth=3, markersize=6, 
                           color='#A23B72', label='Current Model Weekend', alpha=0.8)
        
        axes[1, 0].set_title(f'Weekday vs Weekend: {top_route.replace("_", " ").title()}', 
                            fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Hour of Day')
        axes[1, 0].set_ylabel('Traffic Volume (PCU)')
        axes[1, 0].grid(True, alpha=0.3, linestyle='--')
        axes[1, 0].set_xticks(range(0, 24, 2))
        axes[1, 0].set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 2)], rotation=45)
        axes[1, 0].legend()
        
        # Add rush hour backgrounds
        axes[1, 0].axvspan(8, 10, alpha=0.1, color='orange')
        axes[1, 0].axvspan(17, 19, alpha=0.1, color='red')
        
        # Plot 4: Traffic Level Distribution
        print("Generating traffic level distribution...")
        all_levels = []
        for route in predictions.values():
            for hour_data in route.values():
                all_levels.append(hour_data['weekday_level'])
                all_levels.append(hour_data['weekend_level'])
        
        level_counts = pd.Series(all_levels).value_counts()
        
        axes[1, 1].pie(level_counts.values, labels=level_counts.index, autopct='%1.1f%%', 
                      colors=['green', 'yellow', 'orange', 'red'])
        axes[1, 1].set_title('Traffic Level Distribution (Current Model)', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        # Save the predictions graph
        plt.savefig('current_model_predictions.png', dpi=300, bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        plt.savefig('current_model_predictions.pdf', bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        print("Current model predictions graph saved as 'current_model_predictions.png' and 'current_model_predictions.pdf'")
        
        plt.show()
        
        # Print prediction statistics
        self.print_prediction_statistics(predictions)
    
    def print_prediction_statistics(self, predictions):
        """Print detailed prediction statistics using your current model"""
        print("\n" + "="*60)
        print("YOUR CURRENT MODEL PREDICTION STATISTICS")
        print("Using ONLY Your Current Model Logic")
        print("="*60)
        
        for route, route_predictions in predictions.items():
            print(f"\nRoute: {route.replace('_', ' ').title()}")
            print("-" * 40)
            
            # Get baseline from your empirical stats
            if route == list(predictions.keys())[0]:  # Use first route as example
                baseline = self.empirical_stats['weekday']['by_hour'].get(8, {}).get('avg_pcu', 0)
                print(f"2013 Baseline (Hour 8): {baseline:.1f} PCU (Your EMPIRICAL_STATS)")
            
            # Show predictions
            hourly_data = route_predictions
            peak_hour = max(hourly_data.keys(), key=lambda h: hourly_data[h]['weekday'])
            peak_pcu = hourly_data[peak_hour]['weekday']
            peak_level = hourly_data[peak_hour]['weekday_level']
            avg_pcu = hourly_data[peak_hour]['weekday_avg_pcu']
            
            print(f"Current Model Peak: {peak_hour}:00 (PCU: {peak_pcu:.1f}, Level: {peak_level})")
            print(f"Historical Avg PCU: {avg_pcu:.1f}")
            print(f"Model vs Historical: {((peak_pcu/avg_pcu-1)*100):.1f}% difference" if avg_pcu > 0 else "N/A")
        
        print("="*60)

def main():
    """Main function to generate predictions using ONLY your current model logic"""
    print("="*60)
    print("YOUR CURRENT MODEL PREDICTION ANALYSIS")
    print("Using ONLY Your Current Model Logic - NO MODIFICATIONS")
    print("="*60)
    
    # Initialize predictor
    predictor = CurrentModelSystem()
    
    # Generate predictions using ONLY your current logic
    predictor.plot_current_predictions()
    
    print("\nYour current model prediction analysis complete!")
    print("Graphs show predictions using ONLY your current model system.")

if __name__ == "__main__":
    main()
