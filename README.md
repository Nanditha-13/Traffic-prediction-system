# Traffic Analysis and Prediction Platform

🚀 **Live Deployment:** [https://traffic-prediction-system-amyf.onrender.com](https://traffic-prediction-system-amyf.onrender.com)

A Python and Flask-based traffic analytics repository for corridor-level traffic intelligence. This project combines CSV/PDF data processing, machine learning forecasting, traffic and AQI-aware analysis, and a Flask web API for results delivery.

## Dashboard Preview

![Traffic Prediction Dashboard](docs/images/dashboard-preview.png)

## Key Capabilities

- Traffic ingestion and preprocessing from CSV sources
- Junction- and lane-level analysis with weekday/weekend distinctions
- Machine learning forecasting and future traffic growth modeling
- Route-aware traffic analysis and corridor performance reporting
- AQI-aware calculations integrated into traffic assessment
- Visualization scripts that generate PDF/PNG reports

## Tech Stack

- Backend: Python, Flask, Flask-CORS
- Data/ML: pandas, NumPy, scikit-learn, TensorFlow CPU, XGBoost, statsmodels
- Visualization: matplotlib, seaborn, plotly
- Utilities: geopy, googlemaps, PyPDF2, pdfplumber, joblib

## Project Layout

- `app.py` — main Flask application and API entrypoint
- `config.py` — project paths, model settings, routing and API configuration
- `requirements.txt` — dependency list
- `install_windows.bat` — Windows setup helper
- `data/` — CSV input files and generated local data artifacts
- `models/` — trained or saved model artifacts
- `results/` — generated graphs, reports, and exported assets
- `static/`, `templates/` — web UI assets for Flask
- `docs/` — documentation and reference images
- `logs/` — runtime log files
- `test_*.py` — repo test scripts
- `*.ipynb` — exploratory notebook drafts

## Primary Modules

- `aqi_calculator.py`
- `enhanced_lane_processor.py`
- `new_data_processor.py`
- `new_junction_predictor.py`
- `integrated_predictor.py`
- `advanced_traffic_predictor.py`
- `future_traffic_predictor.py`
- `model_validation.py`
- `models.py`, `models_fixed.py`, `models_backup.py`

## Analysis and Visualization Scripts

- `ml_prediction_graphs.py`
- `actual_ml_prediction_graphs.py`
- `junction_ml_prediction_graphs.py`
- `comprehensive_ml_traffic_graph.py`
- `current_model_graphs.py`
- `future_traffic_growth_trends.py`
- `hourly_traffic_profiles.py`
- `minimal_hourly_profiles.py`
- `simple_hourly_profiles.py`
- Route/junction-specific scripts such as `sl_lhs_*`, `sl_rhs_*`, `marthahalli_*`, `bellandur_*`

## Diagnostics and Maintenance

- `diagnose_models.py`
- `debug_prediction.py`
- `fix_models.py`, `fix_all_issues.py`
- `verify_all_cells.py`, `verify_cell.py`
- `comprehensive_model_test.py`
- `quick_model_check.py`

## Mapping and Data Integration

- `csv_to_backend_mapping.py`
- `csv_to_backend_mapping.json`
- `check_csv_data.py`

## Documentation

- `AQI_INTEGRATION_SUMMARY.md`
- `MODEL_TESTING_GUIDE.md`
- `DATASET_SUMMARY_FOR_GRAPHS.md`

## Prerequisites

- Python 3.10+ recommended
- pip
- Windows 10/11 is the primary supported environment for setup scripts

## Installation

```powershell
cd C:\Traffic
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If you want to use the existing environment in this repository:

```powershell
.\venv\Scripts\Activate.ps1
```

## Running the Application

### Live Deployment
The application is deployed on Render and can be accessed at:
👉 **[https://traffic-prediction-system-amyf.onrender.com](https://traffic-prediction-system-amyf.onrender.com)**

### Local Development
```powershell
python app.py
```

Then open:

- http://localhost:5000

The default web settings are configured in `config.py`.

## Configuration

Update settings in `config.py` before production use:

- `WEB_CONFIG` for Flask host, port, and debug mode
- `ROUTING_CONFIG` for route provider settings
- `GOOGLE_MAPS_CONFIG` and `OPENROUTESERVICE_CONFIG` for API keys
- `MODEL_CONFIG`, `DL_MODEL_CONFIG`, and `FORECAST_CONFIG` for prediction behavior

Use environment variables or a `.env` file for secrets instead of keeping API keys in source.

## Running Tests

```powershell
python test_app_integration.py
python test_ml_integration.py
```

Or run all test files:

```powershell
Get-ChildItem .\test_*.py | ForEach-Object { python $_.FullName }
```

## Outputs

Generated reports and visualizations are usually written to `results/` or the repository root. Common outputs include:

- ML prediction graphs
- Junction-level forecast results
- Weekday versus weekend comparison reports
- Future traffic growth trend summaries

## Notes

- Generated files such as PDFs/PNGs are present in the repository and may be large.
- Draft notebooks are included for experimentation and are not the primary production interface.
- Add a `LICENSE` file if you intend to distribute or open-source this project.

