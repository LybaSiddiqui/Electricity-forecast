# config.example.py
# Copy this to config.py and fill in your real values

ENTSOE_API_KEY      = "YOUR_ENTSOE_API_KEY_HERE"
OPENWEATHER_API_KEY = "YOUR_OPENWEATHER_API_KEY_HERE"
COUNTRY_CODE        = "ES"
CITIES              = ["Madrid", "Valencia", "Bilbao", "Barcelona", "Seville"]
DB_PATH             = "live_data.db"
MODEL_PATH          = "xgb_model.pkl"
IMPUTER_PATH        = "imputer.pkl"
SCALER_PATH         = "scaler.pkl"
FEATURES_PATH       = "feature_names.pkl"
PEAK_THRESHOLD_PATH = "peak_threshold.pkl"
FETCH_INTERVAL_MIN  = 60
FORECAST_HOURS      = 24