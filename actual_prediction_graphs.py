"""
ACTUAL PREDICTION GRAPHS: Using Your Real Prediction Logic
Based on your _predict_single_timeslot function and EMPIRICAL_STATS
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime, timedelta
import json
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (15, 8)
plt.rcParams['font.size'] = 12

class ActualPredictionSystem:
    """Uses YOUR ACTUAL prediction logic from app.py"""
    
    def __init__(self, data_dir="data", results_dir="results"):
        self.data_dir = Path(data_dir)
        self.results_dir = Path(results_dir)
        self.empirical_stats = None
        self.ml_models_available = False  # Your system has this as False
        
    def load_empirical_stats(self):
        """Load YOUR ACTUAL EMPIRICAL_STATS from your processed data"""
        print("Loading YOUR ACTUAL EMPIRICAL_STATS from processed data...")
        
        # Load your processed CSV files (same as your _load_empirical_stats function)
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
        
        # Normalize required columns (YOUR LOGIC)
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
        
        # Vehicle columns (YOUR LOGIC)
        vehicle_cols = [
            'Two Wheelers', 'Auto Rickshaws', 'Cars/Vans/Jeeps', 'City Bus',
            'Long Distance Bus', 'Institutional/Company Bus', 'Mini Bus', 'LCV',
            '2 Axle', '3 Axle', 'Multi Axle', 'Tractor', 'Cycles', 'Bullock Cart', 'Animal Drawn / Others'
        ]
        available_vehicle_cols = [c for c in vehicle_cols if c in df.columns]
        if not available_vehicle_cols:
            pcu_cols = [c for c in df.columns if c.endswith('_pcu')]
            available_vehicle_cols = pcu_cols
        
        # Separate weekday and weekend data (YOUR LOGIC)
        weekday_data = df[df['is_weekend'] == False]
        weekend_data = df[df['is_weekend'] == True]
        
        # Calculate weekday stats (YOUR LOGIC)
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
                
                # Calculate vehicle composition (YOUR LOGIC)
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
        
        # Calculate weekend stats (YOUR LOGIC)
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
                
                # Calculate vehicle composition (YOUR LOGIC)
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
        
        # Set max PCU from actual data (YOUR LOGIC)
        weekday_max_pcu = float(weekday_data['total_pcu'].max()) if not weekday_data.empty else 1000.0
        weekend_max_pcu = float(weekend_data['total_pcu'].max()) if not weekend_data.empty else 1000.0
        
        # Create EMPIRICAL_STATS (YOUR STRUCTURE)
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
        
        print(f"Loaded EMPIRICAL_STATS:")
        print(f"- Weekday hours: {sorted(weekday_by_hour.keys())}")
        print(f"- Weekend hours: {sorted(weekend_by_hour.keys())}")
        print(f"- Weekday max PCU: {weekday_max_pcu}")
        print(f"- Weekend max PCU: {weekend_max_pcu}")
        
        return True
    
    def predict_single_timeslot(self, origin, destination, when):
        """YOUR ACTUAL _predict_single_timeslot function from app.py"""
        
        if not self.empirical_stats:
            return None
        
        hour = when.hour
        day_of_week = when.weekday()
        is_weekend = day_of_week >= 5
        
        # Build data-driven feature values from empirical stats (YOUR LOGIC)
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
        
        # YOUR FEATURE ENGINEERING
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
        
        # YOUR PREDICTION LOGIC
        try:
            if self.ml_models_available and hasattr(self, 'prediction_model') and self.prediction_model.ensemble:
                pred = self.prediction_model.predict(features)
                prediction = float(pred[0]) if isinstance(pred, (np.ndarray, list, tuple)) else float(pred)
            else:
                # Use empirical data directly when ML models not available (YOUR ACTUAL LOGIC)
                prediction = avg_pcu
        except Exception:
            # YOUR FALLBACK LOGIC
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
        
        # YOUR CLAMPING LOGIC
        if is_weekend:
            prediction = max(0.0, min(prediction, self.empirical_stats['weekend'].get('max_pcu', 4000.0)))
        else:
            prediction = max(0.0, min(prediction, self.empirical_stats['weekday'].get('max_pcu', 560.0)))
        
        # YOUR TRAFFIC LEVEL CLASSIFICATION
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
    
    def predict_future_traffic(self, origin, destination, future_date, hour, is_weekend=False):
        """Predict future traffic using YOUR logic with growth factors"""
        
        # Create future datetime
        future_datetime = datetime(future_date, 1, 1) + timedelta(hours=hour)
        if is_weekend:
            future_datetime = future_datetime.replace(day=6)  # Saturday
        
        # Get prediction using YOUR logic
        prediction = self.predict_single_timeslot(origin, destination, future_datetime)
        
        if prediction:
            # Apply growth factor for future years (based on your data patterns)
            years_ahead = future_date - 2013
            growth_rate = 0.05  # 5% annual growth (you can adjust this)
            growth_factor = (1 + growth_rate) ** years_ahead
            
            # Apply growth to traffic volume
            prediction['traffic_volume'] = prediction['traffic_volume'] * growth_factor
            
            # Reclassify traffic level after growth
            if is_weekend:
                if prediction['traffic_volume'] <= 1500:
                    prediction['traffic_level'], prediction['color'] = "Low", "green"
                elif prediction['traffic_volume'] <= 2500:
                    prediction['traffic_level'], prediction['color'] = "Medium", "yellow"
                elif prediction['traffic_volume'] <= 3500:
                    prediction['traffic_level'], prediction['color'] = "High", "orange"
                else:
                    prediction['traffic_level'], prediction['color'] = "Severe", "red"
            else:
                if prediction['traffic_volume'] <= 200:
                    prediction['traffic_level'], prediction['color'] = "Low", "green"
                elif prediction['traffic_volume'] <= 400:
                    prediction['traffic_level'], prediction['color'] = "Medium", "yellow"
                elif prediction['traffic_volume'] <= 500:
                    prediction['traffic_level'], prediction['color'] = "High", "orange"
                else:
                    prediction['traffic_level'], prediction['color'] = "Severe", "red"
        
        return prediction
    
    def generate_future_predictions(self, target_years=[2024, 2030, 2040, 2050]):
        """Generate future predictions using YOUR actual logic"""
        
        print("Generating future predictions using YOUR ACTUAL prediction logic...")
        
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
            
            for year in target_years:
                hourly_predictions = {}
                
                for hour in range(24):
                    # Weekday prediction
                    weekday_pred = self.predict_future_traffic(origin, destination, year, hour, False)
                    # Weekend prediction
                    weekend_pred = self.predict_future_traffic(origin, destination, year, hour, True)
                    
                    hourly_predictions[hour] = {
                        'weekday': weekday_pred['traffic_volume'] if weekday_pred else 0,
                        'weekend': weekend_pred['traffic_volume'] if weekend_pred else 0,
                        'weekday_level': weekday_pred['traffic_level'] if weekday_pred else 'Low',
                        'weekend_level': weekend_pred['traffic_level'] if weekend_pred else 'Low',
                        'weekday_avg_pcu': weekday_pred['avg_pcu'] if weekday_pred else 0,
                        'weekend_avg_pcu': weekend_pred['avg_pcu'] if weekend_pred else 0
                    }
                
                route_predictions[year] = hourly_predictions
            
            predictions[route_key] = route_predictions
        
        return predictions
    
    def plot_future_predictions(self, target_years=[2024, 2030, 2040, 2050]):
        """Plot future predictions using YOUR actual logic"""
        
        if not self.load_empirical_stats():
            return
        
        # Generate predictions using YOUR logic
        predictions = self.generate_future_predictions(target_years)
        
        if not predictions:
            print("No predictions generated!")
            return
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(20, 15))
        fig.suptitle('Future Traffic Predictions: Using YOUR ACTUAL Prediction Logic (2024-2050)', 
                    fontsize=20, fontweight='bold', y=0.98)
        
        # Plot 1: Historical vs Future for Top Route
        print("Generating historical vs future comparison using YOUR logic...")
        top_route = list(predictions.keys())[0]
        
        # Get historical data for comparison
        historical_weekday = self.empirical_stats['weekday']['by_hour']
        historical_weekend = self.empirical_stats['weekend']['by_hour']
        
        # Plot historical weekday data
        hours = list(historical_weekday.keys())
        historical_pcu = [historical_weekday[h]['avg_pcu'] for h in hours]
        
        axes[0, 0].plot(hours, historical_pcu, 
                       marker='o', linewidth=3, markersize=6, 
                       color='#2E86AB', label='2013 Historical (Weekday)', alpha=0.8)
        
        # Plot future predictions
        colors = ['#A23B72', '#F18F01', '#C73E1D', '#7209B7']
        for i, year in enumerate(target_years):
            if year in predictions[top_route]:
                hourly_data = predictions[top_route][year]
                hours = list(hourly_data.keys())
                weekday_pcu = [hourly_data[h]['weekday'] for h in hours]
                
                axes[0, 0].plot(hours, weekday_pcu, 
                               marker='s', linewidth=2, markersize=5, 
                               color=colors[i % len(colors)], 
                               label=f'{year} Predicted (Weekday)', alpha=0.8)
        
        axes[0, 0].set_title(f'Historical vs Future: {top_route.replace("_", " ").title()}', 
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
        print("Generating route comparison using YOUR logic...")
        route_names = list(predictions.keys())[:4]
        
        for i, route in enumerate(route_names):
            if 2030 in predictions[route]:
                hourly_data = predictions[route][2030]
                hours = list(hourly_data.keys())
                weekday_pcu = [hourly_data[h]['weekday'] for h in hours]
                
                axes[0, 1].plot(hours, weekday_pcu, 
                               marker='o', linewidth=2, markersize=4, 
                               label=route.replace('_', ' ').title(), alpha=0.8)
        
        axes[0, 1].set_title('Route Comparison: 2030 Predictions (Weekday)', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Hour of Day')
        axes[0, 1].set_ylabel('Traffic Volume (PCU)')
        axes[0, 1].grid(True, alpha=0.3, linestyle='--')
        axes[0, 1].set_xticks(range(0, 24, 2))
        axes[0, 1].set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 2)], rotation=45)
        axes[0, 1].legend()
        
        # Add rush hour backgrounds
        axes[0, 1].axvspan(8, 10, alpha=0.1, color='orange')
        axes[0, 1].axvspan(17, 19, alpha=0.1, color='red')
        
        # Plot 3: Weekday vs Weekend Future Predictions
        print("Generating weekday vs weekend using YOUR logic...")
        if top_route in predictions and 2040 in predictions[top_route]:
            hourly_data = predictions[top_route][2040]
            hours = list(hourly_data.keys())
            weekday_pcu = [hourly_data[h]['weekday'] for h in hours]
            weekend_pcu = [hourly_data[h]['weekend'] for h in hours]
            
            axes[1, 0].plot(hours, weekday_pcu, 
                           marker='o', linewidth=3, markersize=6, 
                           color='#2E86AB', label='2040 Weekday', alpha=0.8)
            
            axes[1, 0].plot(hours, weekend_pcu, 
                           marker='s', linewidth=3, markersize=6, 
                           color='#A23B72', label='2040 Weekend', alpha=0.8)
        
        axes[1, 0].set_title(f'Weekday vs Weekend: {top_route.replace("_", " ").title()} (2040)', 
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
        
        # Plot 4: Traffic Growth Over Time
        print("Generating traffic growth using YOUR logic...")
        years = list(range(2013, 2051, 5))
        peak_hour_traffic = []
        
        for year in years:
            if year == 2013:
                # Use historical data
                peak_traffic = max([historical_weekday[h]['avg_pcu'] for h in historical_weekday])
            else:
                # Use predictions
                if top_route in predictions and year in predictions[top_route]:
                    hourly_data = predictions[top_route][year]
                    peak_traffic = max([hourly_data[h]['weekday'] for h in hourly_data])
                else:
                    peak_traffic = 0
            
            peak_hour_traffic.append(peak_traffic)
        
        axes[1, 1].plot(years, peak_hour_traffic, 
                       marker='o', linewidth=3, markersize=8, 
                       color='#C73E1D', label='Peak Hour Traffic')
        
        # Add growth rate annotations
        for i, year in enumerate(years[1:], 1):
            if peak_hour_traffic[i] > 0 and peak_hour_traffic[i-1] > 0:
                growth = ((peak_hour_traffic[i] - peak_hour_traffic[i-1]) / peak_hour_traffic[i-1]) * 100
                axes[1, 1].annotate(f'+{growth:.1f}%', 
                                   xy=(year, peak_hour_traffic[i]), 
                                   xytext=(year, peak_hour_traffic[i] + 20),
                                   ha='center', fontsize=10,
                                   bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        
        axes[1, 1].set_title('Traffic Growth Projection (Peak Hour)', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Year')
        axes[1, 1].set_ylabel('Peak Hour PCU')
        axes[1, 1].grid(True, alpha=0.3, linestyle='--')
        axes[1, 1].legend()
        
        plt.tight_layout()
        
        # Save the predictions graph
        plt.savefig('actual_prediction_graphs.png', dpi=300, bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        plt.savefig('actual_prediction_graphs.pdf', bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        print("Actual prediction graphs saved as 'actual_prediction_graphs.png' and 'actual_prediction_graphs.pdf'")
        
        plt.show()
        
        # Print prediction statistics
        self.print_prediction_statistics(predictions, target_years)
    
    def print_prediction_statistics(self, predictions, target_years):
        """Print detailed prediction statistics using YOUR logic"""
        print("\n" + "="*60)
        print("YOUR ACTUAL PREDICTION LOGIC STATISTICS")
        print("Based on Your _predict_single_timeslot Function")
        print("="*60)
        
        for route, route_predictions in predictions.items():
            print(f"\nRoute: {route.replace('_', ' ').title()}")
            print("-" * 40)
            
            # Get baseline from your empirical stats
            if route == list(predictions.keys())[0]:  # Use first route as example
                baseline = self.empirical_stats['weekday']['by_hour'].get(8, {}).get('avg_pcu', 0)
                print(f"2013 Baseline (Hour 8): {baseline:.1f} PCU (Your EMPIRICAL_STATS)")
            
            # Show predictions
            for year in target_years:
                if year in route_predictions:
                    hourly_data = route_predictions[year]
                    peak_hour = max(hourly_data.keys(), key=lambda h: hourly_data[h]['weekday'])
                    peak_pcu = hourly_data[peak_hour]['weekday']
                    peak_level = hourly_data[peak_hour]['weekday_level']
                    avg_pcu = hourly_data[peak_hour]['weekday_avg_pcu']
                    
                    if peak_pcu > 0:
                        growth_factor = peak_pcu / avg_pcu if avg_pcu > 0 else 1
                        print(f"{year}: Peak {peak_hour}:00 (PCU: {peak_pcu:.1f}, Level: {peak_level}, Growth: {((growth_factor-1)*100):.1f}%)")
        
        print("="*60)

def main():
    """Main function to generate predictions using YOUR actual logic"""
    print("="*60)
    print("YOUR ACTUAL PREDICTION LOGIC ANALYSIS")
    print("Using Your _predict_single_timeslot Function")
    print("="*60)
    
    # Initialize predictor
    predictor = ActualPredictionSystem()
    
    # Generate predictions using YOUR logic
    predictor.plot_future_predictions(
        target_years=[2024, 2030, 2040, 2050]
    )
    
    print("\nYour actual prediction logic analysis complete!")
    print("Graphs show predictions using YOUR ACTUAL prediction system from app.py")

if __name__ == "__main__":
    main()
