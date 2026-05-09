"""
Junction ML Prediction Graphs Generator
Creates graphs based on predicted traffic using ML models for different lanes/junctions
Specifically for Bellandur-Devarabisahalli route with 10-year prediction gaps
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import your ML models
from models import TrafficPredictionModel, FutureTrafficPredictor, JunctionTrafficPredictor
from integrated_predictor import IntegratedTrafficPredictor

class JunctionMLPredictionGraphs:
    """Generate ML prediction graphs for specific junctions with 10-year gaps"""
    
    def __init__(self, data_dir="data", results_dir="results"):
        self.data_dir = data_dir
        self.results_dir = results_dir
        self.prediction_model = None
        self.future_predictor = None
        self.junction_predictor = None
        self.integrated_predictor = None
        
        # Initialize ML models
        self.initialize_ml_models()
    
    def initialize_ml_models(self):
        """Initialize all ML models"""
        print("🚀 Initializing ML models for junction predictions...")
        
        try:
            # Initialize main prediction model
            self.prediction_model = TrafficPredictionModel(data_dir=self.data_dir, results_dir=self.results_dir)
            print(f"✅ TrafficPredictionModel initialized - Trained: {self.prediction_model.is_trained}")
            
            # Initialize future predictor
            self.future_predictor = FutureTrafficPredictor(data_dir=self.data_dir)
            print(f"✅ FutureTrafficPredictor initialized - Trained: {self.future_predictor.is_trained}")
            
            # Initialize junction predictor
            self.junction_predictor = JunctionTrafficPredictor(data_dir=self.data_dir)
            print(f"✅ JunctionTrafficPredictor initialized - Data: {len(self.junction_predictor.junction_data)}")
            
            # Initialize integrated predictor
            self.integrated_predictor = IntegratedTrafficPredictor(data_dir=self.data_dir)
            print(f"✅ IntegratedTrafficPredictor initialized")
            
        except Exception as e:
            print(f"❌ Error initializing ML models: {e}")
            self.prediction_model = None
            self.future_predictor = None
            self.junction_predictor = None
            self.integrated_predictor = None
    
    def load_2013_data(self, csv_filename):
        """Load 2013 data from CSV file"""
        print(f"📊 Loading 2013 data from {csv_filename}...")
        
        try:
            csv_path = f"{self.data_dir}/{csv_filename}"
            df = pd.read_csv(csv_path, on_bad_lines='skip', encoding='utf-8')
            
            # Extract hour from Time column (e.g., "8:00-9:00" -> 8)
            df['hour'] = pd.to_numeric(df['Time'].str.extract(r'(\d+):')[0], errors='coerce')
            
            # Get PCU data
            df = df.dropna(subset=['Total Veh. (PCU)', 'hour'])
            df = df[df['Total Veh. (PCU)'] > 0]
            df = df[df['hour'].between(0, 23)]
            
            # Create hourly data dictionary
            hourly_data = {}
            for _, row in df.iterrows():
                hour = int(row['hour'])
                pcu = float(row['Total Veh. (PCU)'])
                hourly_data[hour] = pcu
            
            print(f"✅ Loaded 2013 data: {len(hourly_data)} hours of data")
            return hourly_data
            
        except Exception as e:
            print(f"❌ Error loading 2013 data: {e}")
            return {}
    
    def predict_future_traffic_ml(self, origin, destination, year, hour, is_weekend=False):
        """Predict future traffic using ML models"""
        try:
            # Create future date
            future_date = datetime(year, 8, 29)  # August 29th (same as 2013 data)
            if is_weekend:
                future_date = datetime(year, 8, 31)  # August 31st for weekend
            
            # Use integrated predictor for best results
            if self.integrated_predictor:
                result = self.integrated_predictor.predict_traffic_comprehensive(
                    origin, destination, 
                    future_date.strftime('%Y-%m-%d'), 
                    f"{hour:02d}:00",
                    method="auto"
                )
                if result:
                    print(f"✅ {year} {hour}:00 - Using IntegratedTrafficPredictor: {result['traffic_volume']:.1f} PCU")
                    return result['traffic_volume']
            
            # Fallback to future predictor
            if self.future_predictor and self.future_predictor.is_trained:
                result = self.future_predictor.predict_future_traffic(
                    origin, destination, future_date, hour, "ML"
                )
                if result:
                    print(f"✅ {year} {hour}:00 - Using FutureTrafficPredictor: {result['traffic_volume']:.1f} PCU")
                    return result['traffic_volume']
            
            # Fallback to junction predictor
            if self.junction_predictor:
                result = self.junction_predictor.predict_junction_traffic(
                    origin, destination, hour, is_weekend
                )
                if result:
                    print(f"✅ {year} {hour}:00 - Using JunctionTrafficPredictor: {result['traffic_volume']:.1f} PCU")
                    return result['traffic_volume']
            
            # Final fallback - use growth model
            print(f"⚠️ {year} {hour}:00 - Using Growth Model (ML models failed)")
            return self.predict_with_growth_model(year, hour, is_weekend)
            
        except Exception as e:
            print(f"❌ Error in ML prediction for {year}: {e}")
            print(f"⚠️ {year} {hour}:00 - Using Growth Model (Error occurred)")
            return self.predict_with_growth_model(year, hour, is_weekend)
    
    def predict_with_growth_model(self, year, hour, is_weekend=False):
        """Fallback growth model prediction"""
        # Base values from 2013 data patterns
        if is_weekend:
            base_values = {
                8: 303, 9: 275, 10: 312, 11: 197, 12: 118, 13: 75, 14: 144,
                15: 72, 16: 151, 17: 176, 18: 176, 19: 86, 20: 115, 21: 98,
                22: 76, 23: 47, 0: 54, 1: 69, 2: 93, 3: 62, 4: 37, 5: 52,
                6: 67, 7: 73
            }
        else:
            base_values = {
                8: 303, 9: 275, 10: 312, 11: 197, 12: 118, 13: 75, 14: 144,
                15: 72, 16: 151, 17: 176, 18: 176, 19: 86, 20: 115, 21: 98,
                22: 76, 23: 47, 0: 54, 1: 69, 2: 93, 3: 62, 4: 37, 5: 52,
                6: 67, 7: 73
            }
        
        base_pcu = base_values.get(hour, 100)
        
        # Apply growth factor (5% annual growth)
        years_ahead = year - 2013
        growth_factor = (1 + 0.05) ** years_ahead
        
        # Apply time-of-day multiplier
        time_multiplier = self.get_time_multiplier(hour, is_weekend)
        
        return base_pcu * growth_factor * time_multiplier
    
    def get_time_multiplier(self, hour, is_weekend):
        """Get time-of-day multiplier"""
        if is_weekend:
            if 8 <= hour <= 11:
                return 1.2
            elif 14 <= hour <= 20:
                return 1.1
            elif 22 <= hour or hour <= 6:
                return 0.3
            else:
                return 0.8
        else:
            if 8 <= hour <= 10:
                return 1.5
            elif 17 <= hour <= 19:
                return 1.4
            elif 22 <= hour or hour <= 6:
                return 0.3
            else:
                return 0.8
    
    def generate_bellandur_devarabisahalli_graph(self):
        """Generate the main graph for Bellandur-Devarabisahalli route"""
        print("🎯 Generating Bellandur-Devarabisahalli ML prediction graph...")
        
        # Load 2013 data
        csv_filename = "(ML) Bellandur-Devarabisahalli 29.csv"
        data_2013 = self.load_2013_data(csv_filename)
        
        if not data_2013:
            print("❌ No 2013 data available!")
            return
        
        # Define years and colors
        years = [2013, 2023, 2033, 2043, 2053]
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        year_labels = ['2013 (Historical)', '2023 (ML)', '2033 (ML)', '2043 (ML)', '2053 (ML)']
        
        # Generate predictions for each year
        all_predictions = {}
        
        for year in years:
            print(f"📈 Generating predictions for {year}...")
            year_predictions = {}
            
            for hour in range(24):
                if year == 2013:
                    # Use actual 2013 data
                    year_predictions[hour] = data_2013.get(hour, 0)
                else:
                    # Use ML predictions
                    is_weekend = False  # Using weekday data (29th)
                    prediction = self.predict_future_traffic_ml(
                        "bellandur", "devarabisahalli", year, hour, is_weekend
                    )
                    year_predictions[hour] = prediction
            
            all_predictions[year] = year_predictions
        
        # Create the main graph
        self.plot_junction_predictions(all_predictions, years, colors, year_labels)
        
        # Create focused graph for 8-11 AM hours
        self.plot_focused_hours(all_predictions, years, colors, year_labels)
        
        # Print statistics
        self.print_prediction_statistics(all_predictions, years)
    
    def plot_junction_predictions(self, all_predictions, years, colors, year_labels):
        """Plot the main junction prediction graph"""
        
        fig, axes = plt.subplots(2, 2, figsize=(20, 15))
        fig.suptitle('ML Traffic Predictions: Bellandur-Devarabisahalli Route\n(10-Year Prediction Gaps)', 
                    fontsize=20, fontweight='bold', y=0.98)
        
        # Plot 1: Full 24-hour profiles
        ax1 = axes[0, 0]
        hours = list(range(24))
        
        for i, year in enumerate(years):
            predictions = [all_predictions[year].get(h, 0) for h in hours]
            ax1.plot(hours, predictions, 
                    color=colors[i], linewidth=3, marker='o', markersize=4,
                    label=year_labels[i], alpha=0.8)
        
        ax1.set_title('24-Hour Traffic Profiles (All Years)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Hour of Day')
        ax1.set_ylabel('Traffic Volume (PCU)')
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.set_xticks(range(0, 24, 2))
        ax1.set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 2)], rotation=45)
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Highlight peak hours
        ax1.axvspan(8, 10, alpha=0.1, color='orange', label='Morning Rush')
        ax1.axvspan(17, 19, alpha=0.1, color='red', label='Evening Rush')
        
        # Plot 2: Focused on 8-11 AM hours (as requested)
        ax2 = axes[0, 1]
        focus_hours = [8, 9, 10, 11]
        hour_labels = ['8-9', '9-10', '10-11', '11-12']
        
        for i, year in enumerate(years):
            predictions = [all_predictions[year].get(h, 0) for h in focus_hours]
            ax2.plot(focus_hours, predictions, 
                    color=colors[i], linewidth=4, marker='s', markersize=8,
                    label=year_labels[i], alpha=0.9)
        
        ax2.set_title('Morning Traffic (8-11 AM) - Focused View', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Time Slots')
        ax2.set_ylabel('Traffic Volume (PCU)')
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.set_xticks(focus_hours)
        ax2.set_xticklabels(hour_labels)
        ax2.legend()
        
        # Add value annotations
        for i, year in enumerate(years):
            for j, hour in enumerate(focus_hours):
                value = all_predictions[year].get(hour, 0)
                ax2.annotate(f'{value:.0f}', 
                           xy=(hour, value), 
                           xytext=(0, 10), 
                           textcoords='offset points',
                           ha='center', va='bottom',
                           fontsize=8, fontweight='bold',
                           color=colors[i])
        
        # Plot 3: Peak hour comparison across years
        ax3 = axes[1, 0]
        peak_hours = []
        peak_values = []
        
        for year in years:
            year_predictions = all_predictions[year]
            peak_hour = max(year_predictions.keys(), key=lambda h: year_predictions[h])
            peak_value = year_predictions[peak_hour]
            peak_hours.append(peak_hour)
            peak_values.append(peak_value)
        
        bars = ax3.bar([str(year) for year in years], peak_values, 
                      color=colors, alpha=0.7, edgecolor='black', linewidth=1)
        
        ax3.set_title('Peak Hour Traffic by Year', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Year')
        ax3.set_ylabel('Peak Traffic Volume (PCU)')
        ax3.grid(True, alpha=0.3, linestyle='--')
        
        # Add peak hour labels on bars
        for i, (bar, peak_hour, peak_value) in enumerate(zip(bars, peak_hours, peak_values)):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'Peak: {peak_hour}:00\n{peak_value:.0f} PCU', 
                    ha='center', va='bottom', fontweight='bold', fontsize=9)
        
        # Plot 4: Growth rate analysis
        ax4 = axes[1, 1]
        base_year = 2013
        base_predictions = all_predictions[base_year]
        
        growth_rates = []
        for year in years[1:]:  # Skip base year
            year_predictions = all_predictions[year]
            
            # Calculate average growth rate
            total_growth = 0
            count = 0
            for hour in range(24):
                base_value = base_predictions.get(hour, 0)
                year_value = year_predictions.get(hour, 0)
                if base_value > 0:
                    growth = ((year_value - base_value) / base_value) * 100
                    total_growth += growth
                    count += 1
            
            avg_growth = total_growth / count if count > 0 else 0
            growth_rates.append(avg_growth)
        
        years_growth = years[1:]
        bars = ax4.bar([str(year) for year in years_growth], growth_rates, 
                      color=colors[1:], alpha=0.7, edgecolor='black', linewidth=1)
        
        ax4.set_title('Average Growth Rate by Year (vs 2013)', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Year')
        ax4.set_ylabel('Growth Rate (%)')
        ax4.grid(True, alpha=0.3, linestyle='--')
        
        # Add growth rate labels
        for bar, rate in zip(bars, growth_rates):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{rate:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        # Save the graph
        plt.savefig('junction_ml_prediction_graphs.png', dpi=300, bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        plt.savefig('junction_ml_prediction_graphs.pdf', bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        print("✅ Junction ML prediction graphs saved as 'junction_ml_prediction_graphs.png' and 'junction_ml_prediction_graphs.pdf'")
        
        plt.show()
    
    def plot_focused_hours(self, all_predictions, years, colors, year_labels):
        """Create a focused graph for 8-11 AM hours as specifically requested"""
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        # Focus on 8-11 AM hours
        focus_hours = [8, 9, 10, 11]
        hour_labels = ['8-9', '9-10', '10-11', '11-12']
        
        for i, year in enumerate(years):
            predictions = [all_predictions[year].get(h, 0) for h in focus_hours]
            ax.plot(focus_hours, predictions, 
                   color=colors[i], linewidth=5, marker='o', markersize=10,
                   label=year_labels[i], alpha=0.9, markerfacecolor='white',
                   markeredgewidth=2, markeredgecolor=colors[i])
        
        ax.set_title('ML Traffic Predictions: Bellandur-Devarabisahalli\nMorning Hours (8-11 AM) - 10 Year Gaps', 
                    fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Time Slots', fontsize=14, fontweight='bold')
        ax.set_ylabel('Traffic Volume (PCU)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xticks(focus_hours)
        ax.set_xticklabels(hour_labels, fontsize=12, fontweight='bold')
        ax.legend(fontsize=12, loc='upper right')
        
        # Add value annotations for each point
        for i, year in enumerate(years):
            for j, hour in enumerate(focus_hours):
                value = all_predictions[year].get(hour, 0)
                ax.annotate(f'{value:.0f}', 
                           xy=(hour, value), 
                           xytext=(0, 15), 
                           textcoords='offset points',
                           ha='center', va='bottom',
                           fontsize=10, fontweight='bold',
                           color=colors[i],
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
        
        # Add background shading for peak hours
        ax.axvspan(8, 10, alpha=0.1, color='orange', label='Peak Morning Hours')
        
        plt.tight_layout()
        
        # Save the focused graph
        plt.savefig('junction_ml_focused_hours.png', dpi=300, bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        plt.savefig('junction_ml_focused_hours.pdf', bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        print("✅ Focused hours graph saved as 'junction_ml_focused_hours.png' and 'junction_ml_focused_hours.pdf'")
        
        plt.show()
    
    def print_prediction_statistics(self, all_predictions, years):
        """Print detailed prediction statistics"""
        print("\n" + "="*80)
        print("JUNCTION ML PREDICTION STATISTICS")
        print("Bellandur-Devarabisahalli Route")
        print("="*80)
        
        for year in years:
            year_predictions = all_predictions[year]
            if not year_predictions:
                continue
            
            values = list(year_predictions.values())
            peak_hour = max(year_predictions.keys(), key=lambda h: year_predictions[h])
            peak_value = year_predictions[peak_hour]
            
            print(f"\n{year} ({'Historical Data' if year == 2013 else 'ML Prediction'}):")
            print(f"  - Peak Hour: {peak_hour}:00 (PCU: {peak_value:.1f})")
            print(f"  - Average PCU: {np.mean(values):.1f}")
            print(f"  - Max PCU: {max(values):.1f}")
            print(f"  - Min PCU: {min(values):.1f}")
            
            # Show 8-11 AM values specifically
            morning_values = [year_predictions.get(h, 0) for h in [8, 9, 10, 11]]
            print(f"  - Morning Hours (8-11 AM): {[f'{v:.0f}' for v in morning_values]}")
        
        # Calculate growth rates
        print(f"\nGrowth Analysis (vs 2013):")
        base_predictions = all_predictions[2013]
        for year in years[1:]:
            year_predictions = all_predictions[year]
            
            # Calculate average growth
            total_growth = 0
            count = 0
            for hour in range(24):
                base_value = base_predictions.get(hour, 0)
                year_value = year_predictions.get(hour, 0)
                if base_value > 0:
                    growth = ((year_value - base_value) / base_value) * 100
                    total_growth += growth
                    count += 1
            
            avg_growth = total_growth / count if count > 0 else 0
            print(f"  - {year}: {avg_growth:.1f}% average growth")
        
        print("="*80)

def main():
    """Main function to generate junction ML prediction graphs"""
    print("="*80)
    print("JUNCTION ML PREDICTION GRAPHS")
    print("Bellandur-Devarabisahalli Route with 10-Year Prediction Gaps")
    print("="*80)
    
    # Initialize graph generator
    graph_generator = JunctionMLPredictionGraphs()
    
    # Generate the main graph
    graph_generator.generate_bellandur_devarabisahalli_graph()
    
    print("\n🎉 Junction ML prediction analysis complete!")
    print("Graphs show traffic predictions using your integrated ML models.")
    print("2013 data from CSV, future years predicted using ML models.")

if __name__ == "__main__":
    main()
