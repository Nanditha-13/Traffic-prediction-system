"""
Comprehensive ML Traffic Prediction Graph Generator for (SL) LHS Marthahalli-Shobha Route
Creates graphs based on predicted traffic using ML models
Based on 31-08-2013 CSV data with 10-year prediction gaps
Uses actual CSV data for 2013 and ML predictions for future years
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
warnings.filterwarnings('ignore')

# Import your ML models
from models import TrafficPredictionModel, FutureTrafficPredictor, JunctionTrafficPredictor
from integrated_predictor import IntegratedTrafficPredictor

class SLLHSMarthahalliShobhaMLGraph:
    """Generate comprehensive ML prediction graphs for (SL) LHS Marthahalli-Shobha route with 10-year gaps"""
    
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
        print("🚀 Initializing ML models for (SL) LHS Marthahalli-Shobha traffic predictions...")
        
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
    
    def load_2013_weekend_data(self):
        """Load 2013 weekend data from CSV file (August 31, 2013)"""
        print("📊 Loading 2013 weekend data from (SL) LHS Marthahalli-Shobha 31.csv...")
        
        try:
            csv_path = f"{self.data_dir}/(SL) LHS Marthahalli-Shobha 31.csv"
            df = pd.read_csv(csv_path, on_bad_lines='skip', encoding='utf-8')
            
            # Skip the first row if it contains metadata
            if 'Projected year' in str(df.iloc[0, 0]):
                df = df.iloc[1:].reset_index(drop=True)
            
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
            
            print(f"✅ Loaded 2013 weekend data: {len(hourly_data)} hours of data")
            print(f"   Sample data: 8:00 AM = {hourly_data.get(8, 0)} PCU, 9:00 AM = {hourly_data.get(9, 0)} PCU")
            return hourly_data
            
        except Exception as e:
            print(f"❌ Error loading 2013 weekend data: {e}")
            return {}
    
    def predict_future_traffic_ml(self, origin, destination, year, hour, is_weekend=True):
        """Predict future traffic using ML models with proper 2013 baseline"""
        try:
            # For 2013, return the actual CSV data
            if year == 2013:
                return self.get_2013_baseline(hour)
            
            # Create future date (August 31st for weekend)
            future_date = datetime(year, 8, 31)
            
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
    
    def get_2013_baseline(self, hour):
        """Get 2013 baseline data for a specific hour"""
        # Load 2013 data if not already loaded
        if not hasattr(self, '_2013_data'):
            self._2013_data = self.load_2013_weekend_data()
        
        return self._2013_data.get(hour, 0)
    
    def predict_with_growth_model(self, year, hour, is_weekend=True):
        """Fallback growth model prediction"""
        # Base values from 2013 data patterns for (SL) LHS Marthahalli-Shobha
        base_values = {
            8: 25, 9: 22, 10: 25, 11: 33, 12: 35, 13: 38, 14: 32,
            15: 27, 16: 24, 17: 47, 18: 93, 19: 49, 20: 10, 21: 8,
            22: 8, 23: 7, 0: 7, 1: 4, 2: 5, 3: 6, 4: 5, 5: 3,
            6: 13, 7: 0
        }
        
        base_pcu = base_values.get(hour, 20)
        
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
    
    def generate_comprehensive_graph(self):
        """Generate the comprehensive graph for (SL) LHS Marthahalli-Shobha route"""
        print("🎯 Generating comprehensive (SL) LHS Marthahalli-Shobha ML prediction graph...")
        
        # Load 2013 data
        data_2013 = self.load_2013_weekend_data()
        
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
                # Use ML predictions for all years (including 2013 for consistency)
                is_weekend = True  # Using weekend data (31st)
                prediction = self.predict_future_traffic_ml(
                    "marthahalli", "shobha", year, hour, is_weekend
                )
                year_predictions[hour] = prediction
            
            all_predictions[year] = year_predictions
        
        # Create the comprehensive graph
        self.plot_comprehensive_predictions(all_predictions, years, colors, year_labels)
        
        # Print statistics
        self.print_comprehensive_statistics(all_predictions, years)
    
    def plot_comprehensive_predictions(self, all_predictions, years, colors, year_labels):
        """Plot the comprehensive prediction graph with all time slots"""
        
        fig, axes = plt.subplots(2, 2, figsize=(24, 16))
        fig.suptitle('Comprehensive ML Traffic Predictions: (SL) LHS Marthahalli-Shobha Route\n(Weekend Data - August 31st, 10-Year Prediction Gaps)', 
                    fontsize=22, fontweight='bold', y=0.98)
        
        # Plot 1: Full 24-hour profiles with all time slots
        ax1 = axes[0, 0]
        hours = list(range(24))
        hour_labels = [f'{h:02d}:00-{h+1:02d}:00' for h in hours]
        
        for i, year in enumerate(years):
            predictions = [all_predictions[year].get(h, 0) for h in hours]
            ax1.plot(hours, predictions, 
                    color=colors[i], linewidth=4, marker='o', markersize=6,
                    label=year_labels[i], alpha=0.9)
        
        ax1.set_title('Complete 24-Hour Traffic Profiles (All Years)', fontsize=16, fontweight='bold')
        ax1.set_xlabel('Time Slots', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Traffic Volume (PCU)', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.set_xticks(hours)
        ax1.set_xticklabels([f'{h:02d}' for h in hours], rotation=45)
        ax1.legend(fontsize=12, loc='upper right')
        
        # Highlight peak hours
        ax1.axvspan(8, 11, alpha=0.1, color='orange', label='Morning Activity')
        ax1.axvspan(18, 21, alpha=0.1, color='red', label='Evening Activity')
        
        # Plot 2: Focused on morning hours (8-11 AM) as specifically requested
        ax2 = axes[0, 1]
        focus_hours = [8, 9, 10, 11]
        focus_labels = ['8-9', '9-10', '10-11', '11-12']
        
        for i, year in enumerate(years):
            predictions = [all_predictions[year].get(h, 0) for h in focus_hours]
            ax2.plot(focus_hours, predictions, 
                    color=colors[i], linewidth=6, marker='s', markersize=10,
                    label=year_labels[i], alpha=0.9, markerfacecolor='white',
                    markeredgewidth=3, markeredgecolor=colors[i])
        
        ax2.set_title('Morning Traffic (8-11 AM) - Detailed View', fontsize=16, fontweight='bold')
        ax2.set_xlabel('Time Slots', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Traffic Volume (PCU)', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.set_xticks(focus_hours)
        ax2.set_xticklabels(focus_labels, fontsize=12, fontweight='bold')
        ax2.legend(fontsize=12, loc='upper right')
        
        # Add value annotations for each point
        for i, year in enumerate(years):
            for j, hour in enumerate(focus_hours):
                value = all_predictions[year].get(hour, 0)
                ax2.annotate(f'{value:.0f}', 
                           xy=(hour, value), 
                           xytext=(0, 20), 
                           textcoords='offset points',
                           ha='center', va='bottom',
                           fontsize=11, fontweight='bold',
                           color=colors[i],
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
        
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
                      color=colors, alpha=0.8, edgecolor='black', linewidth=2)
        
        ax3.set_title('Peak Hour Traffic by Year', fontsize=16, fontweight='bold')
        ax3.set_xlabel('Year', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Peak Traffic Volume (PCU)', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3, linestyle='--')
        
        # Add peak hour labels on bars
        for i, (bar, peak_hour, peak_value) in enumerate(zip(bars, peak_hours, peak_values)):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'Peak: {peak_hour}:00\n{peak_value:.0f} PCU', 
                    ha='center', va='bottom', fontweight='bold', fontsize=10)
        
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
                      color=colors[1:], alpha=0.8, edgecolor='black', linewidth=2)
        
        ax4.set_title('Average Growth Rate by Year (vs 2013)', fontsize=16, fontweight='bold')
        ax4.set_xlabel('Year', fontsize=14, fontweight='bold')
        ax4.set_ylabel('Growth Rate (%)', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3, linestyle='--')
        
        # Add growth rate labels
        for bar, rate in zip(bars, growth_rates):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{rate:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=12)
        
        plt.tight_layout()
        
        # Save the comprehensive graph in the results directory
        os.makedirs(self.results_dir, exist_ok=True)
        
        png_path = os.path.join(self.results_dir, 'sl_lhs_marthahalli_shobha_ml_predictions.png')
        pdf_path = os.path.join(self.results_dir, 'sl_lhs_marthahalli_shobha_ml_predictions.pdf')
        
        plt.savefig(png_path, dpi=300, bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        plt.savefig(pdf_path, bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        print(f"✅ (SL) LHS Marthahalli-Shobha ML traffic prediction graphs saved as:")
        print(f"   📁 PNG: {png_path}")
        print(f"   📁 PDF: {pdf_path}")
        
        plt.show()
    
    def print_comprehensive_statistics(self, all_predictions, years):
        """Print detailed prediction statistics"""
        print("\n" + "="*80)
        print("COMPREHENSIVE ML TRAFFIC PREDICTION STATISTICS")
        print("(SL) LHS Marthahalli-Shobha Route (Weekend Data - August 31st)")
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
    """Main function to generate comprehensive ML traffic prediction graphs for (SL) LHS Marthahalli-Shobha"""
    print("="*80)
    print("COMPREHENSIVE ML TRAFFIC PREDICTION GRAPHS")
    print("(SL) LHS Marthahalli-Shobha Route with 10-Year Prediction Gaps")
    print("Weekend Data (August 31st) - All 24 Hours")
    print("="*80)
    
    # Initialize graph generator
    graph_generator = SLLHSMarthahalliShobhaMLGraph()
    
    # Generate the comprehensive graph
    graph_generator.generate_comprehensive_graph()
    
    print("\n🎉 Comprehensive ML traffic prediction analysis complete!")
    print("Graphs show traffic predictions using your integrated ML models.")
    print("2013 data from CSV, future years predicted using ML models.")
    print("All 24 hourly time slots included with different colors for each year.")

if __name__ == "__main__":
    main()