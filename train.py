# train.py — Train XGBoost on historical CSVs and save artefacts

import pandas as pd
import numpy as np
import joblib
import holidays
import warnings
warnings.filterwarnings("ignore")

from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

from config import (MODEL_PATH, IMPUTER_PATH, FEATURES_PATH,
                    PEAK_THRESHOLD_PATH, SCALER_PATH)

# ── Shared feature engineering (mirrors features.py) ─────────
from features import engineer_features


def load_historical():
    print("Loading historical CSVs …")
    energy  = pd.read_csv("energy_dataset.csv")
    weather = pd.read_csv("weather_features.csv")

    # Timestamps
    energy["time"]    = pd.to_datetime(energy["time"],    utc=True, errors="coerce").dt.floor("h")
    weather["dt_iso"] = pd.to_datetime(weather["dt_iso"], utc=True, errors="coerce").dt.floor("h")
    energy  = energy.dropna(subset=["time"]).copy()
    weather = weather.dropna(subset=["dt_iso"]).copy()

    # Coerce numeric
    for col in energy.columns:
        if energy[col].dtype == object or str(energy[col].dtype).startswith("string"):
            try: energy[col] = pd.to_numeric(energy[col], errors="coerce")
            except: pass
    for col in weather.columns:
        if weather[col].dtype == object or str(weather[col].dtype).startswith("string"):
            try: weather[col] = pd.to_numeric(weather[col], errors="coerce")
            except: pass

    # Aggregate weather (5 cities → hourly mean)
    num_w = [c for c in weather.columns
             if pd.api.types.is_numeric_dtype(weather[c]) and c != "dt_iso"]
    wagg  = weather.groupby("dt_iso")[num_w].mean().reset_index()

    # Merge
    energy = energy.sort_values("time").reset_index(drop=True)
    wagg   = wagg.sort_values("dt_iso").reset_index(drop=True)
    df = pd.merge_asof(energy, wagg, left_on="time", right_on="dt_iso", direction="nearest")
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df = df.sort_values("time").reset_index(drop=True).ffill()

    print(f"  Merged dataset: {df.shape[0]:,} rows")
    return df


def build_feature_matrix(df, target="total_load_actual"):
    """Apply feature engineering and return (X, y, feature_names)."""
    df = engineer_features(df, target=target)

    EXCLUDE = {
        "time", "dt_iso", "weather_main", "weather_description", "weather_icon",
        "weather_id", "city_name", "total_load_forecast",
        "forecast_solar_day_ahead", "forecast_wind_onshore_day_ahead",
        "forecast_wind_offshore_eday_ahead",
        target, "price_actual", "price_day_ahead",
        "is_peak", "ren_bin", "date_only",
    }
    features = [
        c for c in df.columns
        if c not in EXCLUDE and pd.api.types.is_numeric_dtype(df[c])
    ]

    X_raw = df[features].copy()
    X_raw = X_raw.drop(columns=X_raw.columns[X_raw.isna().all()].tolist())
    features = list(X_raw.columns)

    imputer = SimpleImputer(strategy="mean")
    X = pd.DataFrame(imputer.fit_transform(X_raw.astype(float)), columns=features)
    y = df[target].reset_index(drop=True)

    return X, y, features, imputer


def main():
    df = load_historical()

    print("Building feature matrix …")
    X, y, features, imputer = build_feature_matrix(df)
    print(f"  Features: {len(features)}")

    # 80/20 chronological split
    split  = int(len(X) * 0.8)
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr, y_te = y.iloc[:split], y.iloc[split:]

    # Save peak threshold (90th percentile of training demand)
    threshold = float(y_tr.quantile(0.90))
    joblib.dump(threshold, PEAK_THRESHOLD_PATH)
    print(f"  Peak threshold (90th pct): {threshold:,.0f} MW → saved")

    print("Training XGBoost …")
    model = xgb.XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)

    # Evaluate
    pred   = model.predict(X_te)
    mae    = mean_absolute_error(y_te, pred)
    rmse   = np.sqrt(mean_squared_error(y_te, pred))
    r2     = r2_score(y_te, pred)
    print(f"\n  Test MAE  : {mae:,.1f} MW")
    print(f"  Test RMSE : {rmse:,.1f} MW")
    print(f"  Test R²   : {r2:.4f}")

    # Save artefacts
    joblib.dump(model,    MODEL_PATH)
    joblib.dump(imputer,  IMPUTER_PATH)
    joblib.dump(features, FEATURES_PATH)
    print(f"\n  Saved → {MODEL_PATH}, {IMPUTER_PATH}, {FEATURES_PATH}")
    print("\n✅  Training complete. You can now run:  streamlit run dashboard.py")


if __name__ == "__main__":
    main()
