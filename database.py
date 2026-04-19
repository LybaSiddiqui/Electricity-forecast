# database.py — SQLite storage for live actuals and predictions
#
# Three tables:
#   actuals     — real load, generation, weather fetched each hour
#   predictions — model forecasts made for each future hour
#   errors      — difference between prediction and actual (filled in retroactively)

import sqlite3
import pandas as pd
import numpy as np
from datetime import timezone

from config import DB_PATH


def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist yet."""
    conn = get_connection()
    cur  = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS actuals (
            time                        TEXT PRIMARY KEY,
            total_load_actual           REAL,
            price_day_ahead             REAL,
            generation_solar            REAL,
            generation_wind_onshore     REAL,
            generation_wind_offshore    REAL,
            generation_fossil_gas       REAL,
            generation_nuclear          REAL,
            temp                        REAL,
            temp_min                    REAL,
            temp_max                    REAL,
            humidity                    REAL,
            pressure                    REAL,
            wind_speed                  REAL,
            wind_deg                    REAL,
            rain_1h                     REAL,
            snow_3h                     REAL,
            clouds_all                  REAL,
            renewable_gen               REAL,
            renewable_ratio             REAL,
            fetched_at                  TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            target_time     TEXT PRIMARY KEY,
            predicted_load  REAL,
            is_peak         INTEGER,
            made_at         TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS errors (
            time            TEXT PRIMARY KEY,
            actual          REAL,
            predicted       REAL,
            abs_error       REAL,
            pct_error       REAL
        )
    """)

    conn.commit()
    conn.close()
    print("  [DB] Tables ready.")


def upsert_actuals(df: pd.DataFrame):
    """Insert or replace rows in the actuals table."""
    conn = get_connection()
    now  = pd.Timestamp.now(tz="UTC").isoformat()

    for _, row in df.iterrows():
        time_str = pd.Timestamp(row["time"]).isoformat()
        conn.execute("""
            INSERT OR REPLACE INTO actuals
                (time, total_load_actual, price_day_ahead,
                 generation_solar, generation_wind_onshore, generation_wind_offshore,
                 generation_fossil_gas, generation_nuclear,
                 temp, temp_min, temp_max, humidity, pressure,
                 wind_speed, wind_deg, rain_1h, snow_3h, clouds_all,
                 renewable_gen, renewable_ratio, fetched_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            time_str,
            _g(row, "total_load_actual"),
            _g(row, "price_day_ahead"),
            _g(row, "generation_solar"),
            _g(row, "generation_wind_onshore"),
            _g(row, "generation_wind_offshore"),
            _g(row, "generation_fossil_gas"),
            _g(row, "generation_nuclear"),
            _g(row, "temp"),
            _g(row, "temp_min"),
            _g(row, "temp_max"),
            _g(row, "humidity"),
            _g(row, "pressure"),
            _g(row, "wind_speed"),
            _g(row, "wind_deg"),
            _g(row, "rain_1h"),
            _g(row, "snow_3h"),
            _g(row, "clouds_all"),
            _g(row, "renewable_gen"),
            _g(row, "renewable_ratio"),
            now,
        ))
    conn.commit()
    conn.close()


def upsert_predictions(forecast_df: pd.DataFrame, peak_threshold: float):
    """
    Save forecast rows.
    forecast_df must have columns: [time, predicted_load]
    """
    conn = get_connection()
    now  = pd.Timestamp.now(tz="UTC").isoformat()

    for _, row in forecast_df.iterrows():
        time_str = pd.Timestamp(row["time"]).isoformat()
        is_peak  = int(row["predicted_load"] >= peak_threshold)
        conn.execute("""
            INSERT OR REPLACE INTO predictions (target_time, predicted_load, is_peak, made_at)
            VALUES (?, ?, ?, ?)
        """, (time_str, float(row["predicted_load"]), is_peak, now))

    conn.commit()
    conn.close()


def fill_in_errors():
    """
    For any prediction whose target_time has now passed and has an actual value,
    compute and store the error.
    """
    conn = get_connection()
    rows = conn.execute("""
        SELECT p.target_time, p.predicted_load, a.total_load_actual
        FROM predictions p
        JOIN actuals a ON p.target_time = a.time
        WHERE p.target_time NOT IN (SELECT time FROM errors)
          AND a.total_load_actual IS NOT NULL
    """).fetchall()

    for r in rows:
        actual    = r["total_load_actual"]
        predicted = r["predicted_load"]
        abs_err   = abs(actual - predicted)
        pct_err   = abs_err / (actual + 1e-6) * 100
        conn.execute("""
            INSERT OR REPLACE INTO errors (time, actual, predicted, abs_error, pct_error)
            VALUES (?, ?, ?, ?, ?)
        """, (r["target_time"], actual, predicted, abs_err, pct_err))

    conn.commit()
    conn.close()
    if rows:
        print(f"  [DB] Filled in errors for {len(rows)} hours.")


# Read helpers 
def read_actuals(hours_back: int = 200) -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql(f"""
        SELECT * FROM actuals
        ORDER BY time DESC
        LIMIT {hours_back}
    """, conn)
    conn.close()
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.sort_values("time").reset_index(drop=True)


def read_predictions(hours_ahead: int = 24) -> pd.DataFrame:
    conn  = get_connection()
    now   = pd.Timestamp.now(tz="UTC").isoformat()
    limit = hours_ahead + 1
    df = pd.read_sql(f"""
        SELECT * FROM predictions
        WHERE target_time >= '{now}'
        ORDER BY target_time
        LIMIT {limit}
    """, conn)
    conn.close()
    if df.empty:
        return df
    df["target_time"] = pd.to_datetime(df["target_time"], utc=True)
    return df


def read_errors(days_back: int = 7) -> pd.DataFrame:
    conn  = get_connection()
    since = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days_back)).isoformat()
    df = pd.read_sql(f"""
        SELECT * FROM errors
        WHERE time >= '{since}'
        ORDER BY time
    """, conn)
    conn.close()
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def read_recent_for_features(hours_back: int = 200) -> pd.DataFrame:
    """Read recent actuals for lag/rolling feature construction."""
    return read_actuals(hours_back)


# Internal util
def _g(row, col):
    """Safe getter that returns None if column missing or NaN."""
    val = row.get(col, None)
    if val is None:
        return None
    try:
        v = float(val)
        return None if np.isnan(v) else v
    except (TypeError, ValueError):
        return None
