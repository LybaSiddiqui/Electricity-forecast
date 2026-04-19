# scheduler.py — Hourly data fetch + forecast pipeline
#
# It will:
#   1. Immediately fetch data and forecast on startup
#   2. Repeat every FETCH_INTERVAL_MIN minutes
#   3. Log everything to scheduler.log

import logging
import joblib
import numpy as np
import pandas as pd
from datetime import timezone
from apscheduler.schedulers.blocking import BlockingScheduler

from config import (
    MODEL_PATH, IMPUTER_PATH, FEATURES_PATH, PEAK_THRESHOLD_PATH,
    FORECAST_HOURS, FETCH_INTERVAL_MIN,
)
from fetcher  import fetch_all_entsoe, fetch_weather_forecast_averaged, fetch_weather_all_cities
from database import (init_db, upsert_actuals, upsert_predictions,
                       fill_in_errors, read_recent_for_features)
from features import build_live_row

# ── Logging setup ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.FileHandler("scheduler.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)


# ── Load model artefacts once at startup ─────────────────────
log.info("Loading model artefacts …")
try:
    model          = joblib.load(MODEL_PATH)
    imputer        = joblib.load(IMPUTER_PATH)
    feature_names  = joblib.load(FEATURES_PATH)
    peak_threshold = joblib.load(PEAK_THRESHOLD_PATH)
    log.info(f"  Model loaded  |  {len(feature_names)} features  |  Peak ≥ {peak_threshold:,.0f} MW")
except FileNotFoundError as e:
    log.error(f"Model artefacts not found: {e}")
    log.error("Run  python train.py  first!")
    raise


# ── Core hourly job ───────────────────────────────────────────

def hourly_job():
    log.info("=" * 55)
    log.info("Hourly job started")

    # ── 1. Fetch latest actuals from ENTSO-E ──────────────────
    log.info("Fetching ENTSO-E data …")
    try:
        entsoe_df = fetch_all_entsoe(hours_back=200)
        if entsoe_df.empty:
            log.warning("  No ENTSO-E data returned — skipping this cycle.")
            return

        # Fetch current weather and attach to the latest row
        log.info("Fetching current weather …")
        weather_now = fetch_weather_all_cities()
        if weather_now:
            for k, v in weather_now.items():
                entsoe_df[k] = entsoe_df.get(k, v)   # don't overwrite if API returned it

        # Compute renewable features
        # Compute renewable features
        ren = [c for c in ["generation_wind_onshore", "generation_solar",
                            "generation_wind_offshore"] if c in entsoe_df.columns]
        if ren:
            entsoe_df["renewable_gen"] = entsoe_df[ren].fillna(0).sum(axis=1)
            if "total_load_actual" in entsoe_df.columns:
                load = entsoe_df["total_load_actual"].ffill().fillna(1)
                entsoe_df["renewable_ratio"] = entsoe_df["renewable_gen"] / (load + 1)
            print(f"  [Renewables] Solar: {entsoe_df['generation_solar'].iloc[-1] if 'generation_solar' in entsoe_df.columns else 'N/A':.0f} MW, "
                f"Wind: {entsoe_df['generation_wind_onshore'].iloc[-1] if 'generation_wind_onshore' in entsoe_df.columns else 'N/A':.0f} MW")
        else:
            print("  [Renewables] No renewable columns found in ENTSO-E response — check API column names in scheduler.log")
        
        upsert_actuals(entsoe_df)
        log.info(f"  Actuals stored: {len(entsoe_df)} rows")

    except Exception as e:
        log.error(f"ENTSO-E fetch failed: {e}", exc_info=True)
        return

    # ── 2. Fill in past errors (retroactive accuracy tracking) ─
    try:
        fill_in_errors()
    except Exception as e:
        log.warning(f"Error fill-in failed: {e}")

    # ── 3. Fetch weather forecast for next 24 hours ───────────
    log.info("Fetching weather forecast …")
    try:
        weather_fc = fetch_weather_forecast_averaged(hours=FORECAST_HOURS)
    except Exception as e:
        log.warning(f"Weather forecast failed: {e}")
        weather_fc = pd.DataFrame()

    # ── 4. Build feature rows and generate forecast ───────────
    log.info(f"Generating {FORECAST_HOURS}-hour ahead forecast …")
    history_df = read_recent_for_features(hours_back=200)

    if history_df.empty or len(history_df) < 24:
        log.warning("  Not enough history for lag features — skipping forecast.")
        return

    now    = pd.Timestamp.now(tz="UTC").floor("h")
    preds  = []

    for h in range(1, FORECAST_HOURS + 1):
        target_time = now + pd.Timedelta(hours=h)

        # Best-available weather for this forecast step
        if not weather_fc.empty and "time" in weather_fc.columns:
            wf_row = weather_fc[weather_fc["time"] == target_time]
            weather_dict = wf_row.drop(columns=["time"]).iloc[0].to_dict() if not wf_row.empty else {}
        else:
            weather_dict = weather_now  # fall back to current weather

        # Use most recent generation mix as a proxy (no future generation data)
        gen_cols = [c for c in history_df.columns
                    if c.startswith("generation_") and c in feature_names]
        gen_dict = history_df[gen_cols].iloc[-1].to_dict() if gen_cols else {}

        try:
            X_row = build_live_row(
                history_df    = history_df,
                weather_row   = weather_dict,
                generation_row= gen_dict,
                target_horizon_time=target_time,
                feature_names = feature_names,
                imputer       = imputer,
            )
            pred = float(model.predict(X_row)[0])

            # Append the new prediction to the rolling history so the
            # next step's lag_1 is correct
            new_row = history_df.iloc[-1].copy()
            new_row["time"]             = target_time
            new_row["total_load_actual"]= pred
            history_df = pd.concat(
                [history_df, pd.DataFrame([new_row])], ignore_index=True
            )

            preds.append({"time": target_time, "predicted_load": pred})

        except Exception as e:
            log.warning(f"  Forecast failed for {target_time}: {e}")

    if preds:
        fc_df = pd.DataFrame(preds)
        upsert_predictions(fc_df, peak_threshold)
        log.info(f"  Stored {len(fc_df)} forecast rows  |  "
                 f"Peak hours: {(fc_df['predicted_load'] >= peak_threshold).sum()}")

    log.info("Hourly job complete.")


# ── Scheduler setup ───────────────────────────────────────────

def main():
    init_db()

    # Run immediately on startup, then every FETCH_INTERVAL_MIN
    log.info(f"Starting scheduler (interval={FETCH_INTERVAL_MIN} min) …")
    hourly_job()   # first run now

    scheduler = BlockingScheduler(timezone="UTC")
    scheduler.add_job(
        hourly_job,
        trigger="interval",
        minutes=FETCH_INTERVAL_MIN,
        id="hourly_fetch",
    )

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("Scheduler stopped.")


if __name__ == "__main__":
    main()
