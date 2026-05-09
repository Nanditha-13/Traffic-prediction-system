# COMPREHENSIVE DATASET SUMMARY FOR CONFERENCE PAPER GRAPHS

## 1. RAW TRAFFIC DATA (45 CSV Files)

### 1.1 Data Structure
All raw CSV files contain the following columns:
- **Time**: Time slot (e.g., "8:00-9:00")
- **Two Wheelers**: Count of two-wheelers
- **Auto Rickshaws**: Count of auto rickshaws
- **Cars/Vans/Jeeps**: Count of cars, vans, jeeps
- **City Bus**: Count of city buses
- **Long Distance Bus**: Count of long distance buses
- **Institutional/Company Bus**: Count of institutional buses
- **Mini Bus**: Count of mini buses
- **LCV**: Count of Light Commercial Vehicles
- **2 Axle**: Count of 2-axle vehicles
- **3 Axle**: Count of 3-axle vehicles
- **Multi Axle**: Count of multi-axle vehicles
- **Tractor**: Count of tractors
- **Total Fast Veh (No.)**: Total fast vehicles count
- **Total Fast Veh (PCU)**: Total fast vehicles in PCU
- **Cycles**: Count of cycles
- **Bullock Cart**: Count of bullock carts
- **Animal Drawn / Others**: Count of animal-drawn vehicles
- **Total Slow Veh (No.)**: Total slow vehicles count
- **Total Slow Veh (PCU)**: Total slow vehicles in PCU
- **Total Veh. (No.)**: Total vehicle count
- **Total Veh. (PCU)**: Total PCU (Passenger Car Units)

### 1.2 Data Categories

#### A. Main Line (ML) Data (12 files)
- `(ML) Bellandur-Devarabisahalli 29.csv` & `31.csv`
- `(ML) Bellandur-Marthahalli 29.csv` & `31.csv`
- `(ML) Bellandur-Shobha 29.csv` & `31.csv`
- `(ML) Marthahalli-Bellandur 29.csv` & `31.csv`
- `(ML) Marthahalli-Intel 29.csv` & `31.csv`
- `(ML) Marthahalli-Shobha 29.csv` & `31.csv`

#### B. Side Line Left Hand Side (SL LHS) Data (12 files)
- `(SL) LHS Bellandur-Intel 29.csv` & `31.csv`
- `(SL) LHS Bellandur-Marthahalli 29.csv` & `31.csv`
- `(SL) LHS Bellandur-Shobha 29.csv` & `31.csv`
- `(SL) LHS Marthahalli-Bellandur 29.csv` & `31.csv`
- `(SL) LHS Marthahalli-Intel 29.csv` & `31.csv`
- `(SL) LHS Marthahalli-Shobha 29.csv` & `31.csv`

#### C. Side Line Right Hand Side (SL RHS) Data (12 files)
- `(SL) RHS Bellandur-Devarabisahalli 29.csv` & `31.csv`
- `(SL) RHS Bellandur-Marthahalli 29.csv` & `31.csv`
- `(SL) RHS Bellandur-Shobha 29.csv` & `31.csv`
- `(SL) RHS Marthahalli-Bellandur 29.csv` & `31.csv`
- `(SL) RHS Marthahalli-Devarabisahalli 29.csv` & `31.csv`
- `(SL) RHS Marthahalli-Shobha 29.csv` & `31.csv`

#### D. Entry/Exit Data (8 files)
- `Devarabisahalli entry 29.csv` & `31.csv`
- `Devarabisahalli exit 29.csv` & `31.csv`
- `shobha entry 29.csv` & `31.csv`
- `shobha exit 29.csv` & `31.csv`

### 1.3 Date Information
- **29th August 2013**: Wednesday (Weekday data)
- **31st August 2013**: Saturday (Weekend data)

## 2. PROCESSED DATA (Results Directory)

### 2.1 Individual Route Processed Files (49 files)
Each processed file contains enhanced data with additional columns:
- All original columns from raw data
- **time_slot**: Time slot identifier
- **start_hour**: Starting hour (0-23)
- **end_hour**: Ending hour (0-23)
- **hour**: Hour of day (0-23)
- **Two Wheelers_pcu**: PCU for two-wheelers
- **Auto Rickshaws_pcu**: PCU for auto rickshaws
- **Cars/Vans/Jeeps_pcu**: PCU for cars/vans/jeeps
- **City Bus_pcu**: PCU for city buses
- **Long Distance Bus_pcu**: PCU for long distance buses
- **Institutional/Company Bus_pcu**: PCU for institutional buses
- **Mini Bus_pcu**: PCU for mini buses
- **LCV_pcu**: PCU for LCVs
- **2 Axle_pcu**: PCU for 2-axle vehicles
- **3 Axle_pcu**: PCU for 3-axle vehicles
- **Multi Axle_pcu**: PCU for multi-axle vehicles
- **Tractor_pcu**: PCU for tractors
- **total_vehicles**: Total vehicle count
- **total_pcu**: Total PCU
- **junction_origin**: Origin junction name
- **junction_destination**: Destination junction name
- **route**: Route identifier (e.g., "bellandur_to_marthahalli")
- **lane_type**: Lane type (ML, SL_LHS, SL_RHS, SL_ML)
- **direction**: Direction of traffic
- **file_source**: Source CSV filename
- **date**: Date of data collection
- **day_of_week**: Day of week (0-6)
- **is_weekend**: Boolean weekend indicator
- **flow_rate**: Traffic flow rate
- **route_hour**: Combined route and hour identifier

### 2.2 Consolidated Data Files
- **all_junction_data_processed.csv**: Combined data from all routes
- **route_statistics.json**: Statistical summary of all routes

## 3. ROUTE STATISTICS DATA

### 3.1 Available Routes (10 routes)
1. **bellandur_to_devarabisahalli**
2. **bellandur_to_marthahalli**
3. **bellandur_to_shobha_iris**
4. **marthahalli_to_bellandur**
5. **marthahalli_to_intel**
6. **marthahalli_to_shobha_iris**
7. **bellandur_to_intel**
8. **marthahalli_to_devarabisahalli**
9. **external_to_devarabisahalli**
10. **devarabisahalli_to_external**
11. **external_to_shobha_iris**
12. **shobha_iris_to_external**

### 3.2 Statistics Available for Each Route
- **total_records**: Number of data points
- **lanes**: Lane-specific statistics
  - **records**: Number of records per lane
  - **avg_pcu**: Average PCU
  - **max_pcu**: Maximum PCU
  - **peak_hour**: Peak hour (currently 0, needs processing)
  - **peak_pcu**: Peak PCU value
- **hourly_stats**: Hourly statistics (currently empty, needs processing)
- **peak_hour**: Overall peak hour
- **peak_pcu**: Overall peak PCU
- **max_pcu**: Maximum PCU across all lanes
- **avg_pcu**: Average PCU across all lanes

## 4. MODEL OUTPUTS & PREDICTIONS

### 4.1 Trained Models
- **traffic_models_cnn_lstm.h5**: CNN-LSTM model weights
- **traffic_models_cnn_lstm_scaler.pkl**: Scaler for CNN-LSTM model
- **traffic_models_scalers.pkl**: General scalers
- **traffic_models_target_scaler.pkl**: Target variable scaler

### 4.2 Prediction Capabilities
Your system can generate predictions for:
- **Traffic Volume (PCU)**: For any route, date, and time
- **Vehicle Composition**: Breakdown by vehicle type
- **Traffic Levels**: Low, Medium, High, Severe
- **AQI Impact**: Air quality index calculations
- **Future Projections**: Up to 2050 with growth scenarios

## 5. CONFIGURATION DATA

### 5.1 Junction Coordinates
- **marthahalli**: 12.9558, 77.7010
- **bellandur**: 12.9352, 77.6780
- **devarabisahalli**: 12.9396, 77.6977
- **shobha_iris**: 12.9299, 77.6815
- **intel**: 12.9304, 77.6847

### 5.2 Vehicle Types & PCU Factors
- **Two Wheelers**: PCU = 0.5
- **Auto Rickshaws**: PCU = 1.0
- **Cars/Vans/Jeeps**: PCU = 1.0
- **City Bus**: PCU = 3.0
- **Long Distance Bus**: PCU = 3.0
- **Institutional/Company Bus**: PCU = 3.0
- **Mini Bus**: PCU = 2.0
- **LCV**: PCU = 2.0
- **2 Axle**: PCU = 2.0
- **3 Axle**: PCU = 3.0
- **Multi Axle**: PCU = 4.0
- **Tractor**: PCU = 2.0
- **Cycles**: PCU = 0.2
- **Bullock Cart**: PCU = 2.0
- **Animal Drawn**: PCU = 1.5

### 5.3 AQI Impact Factors
- **Cars/Vans/Jeeps**: 0.0035 per km
- **Two Wheelers**: 0.00093 per km
- **Auto Rickshaws**: 0.0046 per km
- **LCV**: 0.0116 per km
- **Mini Bus**: 0.0139 per km
- **2 Axle**: 0.0231 per km
- **3 Axle**: 0.0347 per km
- **Multi Axle**: 0.0347 per km
- **Tractor**: 0.0347 per km

## 6. GRAPH PLOTTING RECOMMENDATIONS

### 6.1 Data Sources for Different Graph Types

#### Model Performance Graphs
- Use processed data files for actual vs predicted comparisons
- Use route statistics for accuracy metrics
- Use model weights for feature importance

#### Traffic Pattern Analysis
- Use raw CSV files for hourly patterns
- Use processed files for enhanced analysis
- Use route statistics for comparative analysis

#### Vehicle Composition Analysis
- Use raw CSV files for vehicle type counts
- Use PCU columns for standardized analysis
- Use AQI factors for environmental impact

#### Route Comparison Graphs
- Use route_statistics.json for route comparisons
- Use processed files for detailed route analysis
- Use junction coordinates for geographic visualization

#### Time Series Analysis
- Use processed files with hour column
- Use date information for seasonal analysis
- Use weekend/weekday flags for pattern analysis

### 6.2 Key Metrics for Visualization
- **PCU (Passenger Car Units)**: Primary traffic metric
- **Vehicle Counts**: Raw vehicle numbers
- **Flow Rate**: Traffic flow rate
- **Peak Hours**: Time of maximum traffic
- **Route Performance**: Comparative route analysis
- **AQI Impact**: Environmental considerations

## 7. DATA QUALITY NOTES

### 7.1 Data Completeness
- All routes have data for both weekday (29th) and weekend (31st)
- 24-hour coverage for most routes
- Some routes have missing data for certain hours

### 7.2 Data Consistency
- PCU calculations are consistent across all files
- Vehicle type classifications are standardized
- Time slots are uniform (1-hour intervals)

### 7.3 Data Limitations
- Only 2 days of data (limited temporal coverage)
- Some routes have very low traffic volumes
- Peak hour calculations need refinement

## 8. RECOMMENDED GRAPH IMPLEMENTATION

### 8.1 Python Libraries
- **matplotlib**: Basic plotting
- **seaborn**: Statistical visualizations
- **plotly**: Interactive graphs
- **folium**: Geographic maps
- **pandas**: Data manipulation

### 8.2 Sample Code Structure
```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Load data
raw_data = pd.read_csv('data/(ML) Bellandur-Devarabisahalli 29.csv')
processed_data = pd.read_csv('results/bellandur_to_devarabisahalli_ML_ML_processed.csv')
route_stats = pd.read_json('results/route_statistics.json')

# Create visualizations
# 1. Hourly traffic patterns
# 2. Vehicle composition analysis
# 3. Route comparison charts
# 4. Model performance graphs
# 5. AQI impact analysis
```

This comprehensive dataset provides everything needed for creating robust and clear graphs for your conference paper's results and discussions section.
