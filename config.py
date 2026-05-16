"""
Configuration file for Traffic Analysis Project
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"

# Create directories if they don't exist
for dir_path in [DATA_DIR, MODELS_DIR, RESULTS_DIR, TEMPLATES_DIR, STATIC_DIR]:
    dir_path.mkdir(exist_ok=True)

# PDF file paths
PDF_FILES = {
    "tmc_merged": "tmc 1_merged.pdf",
    "dam_dataset": "dam (2).pdf"
}

# Junction coordinates - ONLY locations with actual CSV data
JUNCTIONS = {
    # Only include junctions that have corresponding CSV files
    "marthahalli": {"lat": 12.9558, "lng": 77.7010, "name": "Marthahalli Junction"},
    "bellandur": {"lat": 12.9352, "lng": 77.6780, "name": "Bellandur Junction"},
    "devarabisahalli": {"lat": 12.9396, "lng": 77.6977, "name": "Devarabisahalli Junction"},
    "shobha_iris": {"lat": 12.9299, "lng": 77.6815, "name": "Sobha Iris"},
    "intel": {"lat": 12.9304, "lng": 77.6847, "name": "Intel Campus"}
}

# Route definitions for Marathalli to Silkboard
ROUTES = {
    "marathalli_to_silkboard": {
        "primary_route": ["marathalli", "bellandur", "devarabissana_halli", "kadabissana_halli", "shobha_iris", "intel_campus", "silkboard"],
        "alternative_routes": [
            ["marathalli", "bellandur_lake", "ecospace", "wipro_corporate", "sarjapur_road", "silkboard"],
            ["marathalli", "bellandur", "sarjapur_road", "silkboard"]
        ],
        "road_name": "Bellandur Road",
        "total_distance_km": 12.5,
        "congestion_prone": True
    }
}

# Junction-to-junction distances (in km) for Bellandur road
JUNCTION_DISTANCES = {
    "marathalli_bellandur": 2.1,
    "bellandur_devarabissana_halli": 1.8,
    "devarabissana_halli_kadabissana_halli": 1.5,
    "kadabissana_halli_shobha_iris": 1.2,
    "shobha_iris_intel_campus": 1.8,
    "intel_campus_silkboard": 2.1,
    "bellandur_bellandur_lake": 0.8,
    "bellandur_lake_ecospace": 1.2,
    "ecospace_wipro_corporate": 1.0,
    "wipro_corporate_sarjapur_road": 1.5,
    "sarjapur_road_silkboard": 2.8
}

# Traffic prediction configuration for future years
FUTURE_PREDICTION_CONFIG = {
    "max_years": 2050,
    "growth_rates": {
        "low_growth": 0.02,      # 2% annual growth
        "medium_growth": 0.05,   # 5% annual growth  
        "high_growth": 0.08,     # 8% annual growth
        "extreme_growth": 0.12   # 12% annual growth
    },
    "seasonal_factors": {
        "monsoon": 1.1,          # 10% increase during monsoon
        "festival": 1.3,         # 30% increase during festivals
        "normal": 1.0            # Normal conditions
    }
}

# Vehicle types and PCU factors (based on Indian Highway Capacity Manual 2017)
VEHICLE_TYPES = {
    "two_wheelers": {"pcu": 0.5, "fuel_efficiency": 60, "fuel_type": "petrol"},
    "auto_rickshaws": {"pcu": 1.0, "fuel_efficiency": 25, "fuel_type": "petrol"},
    "cars_vans_jeeps": {"pcu": 1.0, "fuel_efficiency": 15, "fuel_type": "petrol"},
    "city_bus": {"pcu": 3.0, "fuel_efficiency": 8, "fuel_type": "diesel"},
    "long_distance_bus": {"pcu": 3.0, "fuel_efficiency": 8, "fuel_type": "diesel"},
    "institutional_bus": {"pcu": 3.0, "fuel_efficiency": 8, "fuel_type": "diesel"},
    "mini_bus": {"pcu": 2.0, "fuel_efficiency": 10, "fuel_type": "diesel"},
    "lcv": {"pcu": 2.0, "fuel_efficiency": 12, "fuel_type": "diesel"},
    "2_axle": {"pcu": 2.0, "fuel_efficiency": 8, "fuel_type": "diesel"},
    "3_axle": {"pcu": 3.0, "fuel_efficiency": 6, "fuel_type": "diesel"},
    "multi_axle": {"pcu": 4.0, "fuel_efficiency": 5, "fuel_type": "diesel"},
    "tractor": {"pcu": 2.0, "fuel_efficiency": 15, "fuel_type": "diesel"},
    "cycles": {"pcu": 0.2, "fuel_efficiency": 100, "fuel_type": "manual"},
    "bullock_cart": {"pcu": 2.0, "fuel_efficiency": 0, "fuel_type": "manual"},
    "animal_drawn": {"pcu": 1.5, "fuel_efficiency": 0, "fuel_type": "manual"}
}

# Fuel prices (in INR per liter)
FUEL_PRICES = {
    "petrol": 100,
    "diesel": 85,
    "electric": 8,  # per kWh
    "manual": 0
}

# Traffic congestion thresholds
TRAFFIC_THRESHOLDS = {
    "low": 0.3,
    "medium": 0.6,
    "high": 0.8,
    "severe": 0.9
}

# Level of Service (LOS) thresholds
LOS_THRESHOLDS = {
    "A": {"v_c_ratio": 0.35, "speed": 50, "description": "Free flow"},
    "B": {"v_c_ratio": 0.50, "speed": 40, "description": "Reasonably free flow"},
    "C": {"v_c_ratio": 0.70, "speed": 30, "description": "Stable flow"},
    "D": {"v_c_ratio": 0.85, "speed": 25, "description": "Approaching unstable flow"},
    "E": {"v_c_ratio": 1.00, "speed": 20, "description": "Unstable flow"},
    "F": {"v_c_ratio": 1.00, "speed": 15, "description": "Forced flow"}
}

# Model parameters
MODEL_CONFIG = {
    "sequence_length": 24,  # Use full 24 hours to capture complete daily traffic patterns
    "prediction_horizon": 24,  # hours
    "batch_size": 16,  # Reduced batch size for better convergence
    "epochs": 100,
    "learning_rate": 0.001,
    "validation_split": 0.2,
    "test_split": 0.15  # Increased test split for better evaluation
}

# Deep learning model architecture (improved for better R²)
DL_MODEL_CONFIG = {
    "cnn_filters": [32, 64, 128],
    "cnn_kernel_size": 3,
    "lstm_units": [64, 32],
    "dense_units": [128, 64, 32],
    "dropout_rate": 0.1,  # Reduced dropout for better performance
    "regularization": 0.001  # Reduced regularization
}

# Enhanced routing API configuration
ROUTING_CONFIG = {
    "osrm_base_url": "http://router.project-osrm.org/route/v1",
    "google_maps_api": "https://maps.googleapis.com/maps/api/directions/json",
    "max_alternatives": 5,
    "route_preferences": ["fastest", "shortest", "eco", "avoid_tolls", "avoid_highways"],
    "real_time_traffic": True,
    "traffic_aware_routing": True
}

# Google Maps API configuration (you'll need to add your API key)
GOOGLE_MAPS_CONFIG = {
    "api_key": "OUR_GOOGLE_MAPS_API_KEYY",  # Replace with actual API key
    "base_url": "https://maps.googleapis.com/maps/api",
    "services": ["directions", "distancematrix", "geocoding"],
    "traffic_layers": True
}

# OpenRouteService configuration (preferred open routing provider)
OPENROUTESERVICE_CONFIG = {
    "api_key": "eyJvcmciOiI1YjNjZTM1OTc4NTExMTAwMDFjZjYyNDgiLCJpZCI6ImZjMTAxYTI4MWM2ODQzMjFhNzYxOGQwNjRkNDczOTNjIiwiaCI6Im11cm11cjY0In0=0 in",  # set your ORS API key
    "base_url": "https://api.openrouteservice.org",
    "profile": "driving-car",
    "max_alternatives": 3
}

# Web application configuration
WEB_CONFIG = {
    "host": "0.0.0.0",
    "port": int(os.environ.get("PORT", 5000)),
    "debug": False if os.environ.get("RENDER") else True,
    "secret_key": os.environ.get("SECRET_KEY", "your-secret-key-here")
}

# Optional classical/time-series forecasters
FORECAST_CONFIG = {
    "enable_prophet": True,
    "enable_arima": True,
    # Weights when ensembling with deep models
    "weights": {
        "prophet": 0.2,
        "arima": 0.2
    }
}

# Database configuration
DATABASE_CONFIG = {
    "path": DATA_DIR / "traffic_analysis.db",
    "backup_interval": 24  # hours
}

# Logging configuration
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": PROJECT_ROOT / "logs" / "traffic_analysis.log"
}

# Create logs directory
(PROJECT_ROOT / "logs").mkdir(exist_ok=True)
