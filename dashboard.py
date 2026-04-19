# dashboard.py — Streamlit live forecasting dashboard
# The scheduler.py process must be running in a separate terminal
# for data to stay fresh. The dashboard reads from the SQLite DB.


import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
from datetime import timezone

from database import (read_actuals, read_predictions,
                       read_errors, init_db)
from config  import PEAK_THRESHOLD_PATH, FORECAST_HOURS

# Page config
st.set_page_config(
    page_title= "Live Electricity Demand Forecast",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load peak threshold 
@st.cache_resource
def load_threshold():
    try:
        return joblib.load(PEAK_THRESHOLD_PATH)
    except FileNotFoundError:
        return 30_000.0   # sensible fallback (MW)

PEAK_THRESHOLD = load_threshold()

# Colour palette 
RED   = "#C8102E"
BLUE  = "#002D62"
GREEN = "#4CAF50"
AMBER = "#FF9800"

# Helper: ensure DB exists 
init_db()

# SIDEBAR
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/en/thumb/8/8a/"
             "University_of_Houston_Logo.svg/200px-University_of_Houston_Logo.svg.png",
             width=120)
    st.title("⚡ Dashboard Controls")

    refresh_interval = st.slider(
        "Auto-refresh (seconds)", min_value=30, max_value=300,
        value=60, step=30,
    )
    history_days = st.slider(
        "History window (days)", min_value=1, max_value=14, value=7
    )
    show_raw = st.checkbox("Show raw data tables", value=False)

    st.divider()
    st.markdown("**Data Sources**")
    st.markdown("- 🔋 [ENTSO-E](https://transparency.entsoe.eu)")
    st.markdown("- 🌤 [OpenWeatherMap](https://openweathermap.org)")
    st.caption("Forecasts update every hour via scheduler.py")

    st.divider()
    if st.button("🔄 Refresh Now"):
        st.cache_data.clear()


# AUTO-REFRESH (inject meta refresh tag)
st.markdown(
    f'<meta http-equiv="refresh" content="{refresh_interval}">',
    unsafe_allow_html=True,
)


# LOAD DATA
@st.cache_data(ttl=55)
def load_data(history_days):
    actuals = read_actuals(hours_back=history_days * 24)
    preds   = read_predictions(hours_ahead=FORECAST_HOURS)
    errors  = read_errors(days_back=history_days)
    return actuals, preds, errors

actuals, preds, errors = load_data(history_days)


# HEADER
st.title("⚡ Live Electricity Demand Forecasting Dashboard")
st.caption(f"Spain (ENTSO-E)  ·  XGBoost model  ·  Refreshes every {refresh_interval}s  "
           f"·  Peak threshold: {PEAK_THRESHOLD:,.0f} MW")

now_str = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
st.markdown(f"**Last dashboard load:** `{now_str}`")

# KPI METRICS ROW
col1, col2, col3, col4, col5, col6 = st.columns(6)

def safe_last(series):
    """Return the last non-NaN value of a Series, or None if empty."""
    s = series.dropna()
    return s.iloc[-1] if not s.empty else None

def safe_nth_last(series, n):
    """Return the nth-from-last non-NaN value (n=1 → last, n=2 → second-to-last)."""
    s = series.dropna()
    return s.iloc[-n] if len(s) >= n else None

# Latest actual
latest_actual = safe_last(actuals["total_load_actual"]) if not actuals.empty else None
prev_actual   = safe_nth_last(actuals["total_load_actual"], 2) if not actuals.empty else None
delta_actual  = (latest_actual - prev_actual) if (latest_actual is not None and prev_actual is not None) else None

hour_ago = safe_nth_last(actuals["total_load_actual"], 2) if not actuals.empty else None

col1.metric(
    "Current Load (MW)",
    f"{latest_actual:,.0f}" if latest_actual is not None else "—",
    delta=f"{delta_actual:+,.0f}" if delta_actual is not None else None,
)

col6.metric(
    "1 Hour Ago (MW)",
    f"{hour_ago:,.0f}" if hour_ago is not None else "—",
)

# Next hour prediction
next_pred = preds["predicted_load"].iloc[0] if not preds.empty else None
col2.metric(
    "Next Hour Forecast (MW)",
    f"{next_pred:,.0f}" if next_pred is not None else "—",
)

# Peak alert
peak_count = int(preds["is_peak"].sum()) if not preds.empty and "is_peak" in preds.columns else 0
peak_label = f"🔴 {peak_count} peaks" if peak_count > 0 else "🟢 Clear"
col3.metric("24-Hour Peaks", peak_label)

# 7-day MAE
mae_7d = errors["abs_error"].mean() if not errors.empty else None
col4.metric(
    f"{history_days}-Day Avg MAE (MW)",
    f"{mae_7d:,.0f}" if mae_7d is not None else "—",
)

# Renewable ratio (latest)
ren_ratio = safe_last(actuals["renewable_ratio"]) if not actuals.empty and "renewable_ratio" in actuals.columns else None
col5.metric(
    "Current Renewable Ratio",
    f"{ren_ratio:.1%}" if ren_ratio is not None else "—",
)

st.divider()


# MAIN CHART — Historical + 24-hour forecast
st.subheader("📈 Demand: Recent History + 24-Hour Forecast")

if not actuals.empty:
    fig = go.Figure()

    # Historical actual demand
    fig.add_trace(go.Scatter(
        x=actuals["time"], y=actuals["total_load_actual"],
        mode="lines", name="Actual Demand",
        line=dict(color=BLUE, width=2),
    ))

    # Forecast
    if not preds.empty:
        fig.add_trace(go.Scatter(
            x=preds["target_time"], y=preds["predicted_load"],
            mode="lines+markers", name="Forecast",
            line=dict(color=RED, width=2, dash="dash"),
            marker=dict(size=5),
        ))

        # Peak hours shading
        peak_rows = preds[preds["is_peak"] == 1]
        for _, row in peak_rows.iterrows():
            t = pd.Timestamp(row["target_time"])
            fig.add_vrect(
                x0=(t - pd.Timedelta(minutes=30)).strftime("%Y-%m-%d %H:%M:%S"),
                x1=(t + pd.Timedelta(minutes=30)).strftime("%Y-%m-%d %H:%M:%S"),
                fillcolor="rgba(200,16,46,0.15)",
                line_width=0,
                annotation_text="⚠ Peak",
                annotation_position="top left",
                annotation_font_size=10,
            )

    # Peak threshold line
    fig.add_hline(
        y=PEAK_THRESHOLD,
        line_dash="dot", line_color=AMBER,
        annotation_text=f"Peak threshold ({PEAK_THRESHOLD:,.0f} MW)",
        annotation_position="bottom right",
    )

    # Divider between history and forecast
    now_str = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M:%S")
    fig.add_shape(
        type="line",
        x0=now_str, x1=now_str,
        y0=0, y1=1,
        xref="x", yref="paper",
        line=dict(color="grey", width=1, dash="solid"),
    )
    fig.add_annotation(
        x=now_str, y=1,
        xref="x", yref="paper",
        text="Now", showarrow=False,
        yanchor="bottom", font=dict(color="grey"),
    )

    fig.update_layout(
        height=420,
        xaxis_title="Time (UTC)",
        yaxis_title="Total Load (MW)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        hovermode="x unified",
        margin=dict(l=0, r=0, t=30, b=0),
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No actuals yet — scheduler.py may still be fetching the first batch.")


# TWO COLUMNS — Model accuracy + Renewable impact
left, right = st.columns(2)

with left:
    st.subheader("🎯 Forecast Accuracy Tracker")
    if not errors.empty:
        fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True,
                              subplot_titles=("Absolute Error (MW)", "% Error"))
        fig2.add_trace(go.Scatter(
            x=errors["time"], y=errors["abs_error"],
            mode="lines", name="Abs Error",
            line=dict(color=RED, width=1.5),
        ), row=1, col=1)
        fig2.add_trace(go.Scatter(
            x=errors["time"], y=errors["pct_error"],
            mode="lines", name="% Error",
            line=dict(color=BLUE, width=1.5),
        ), row=2, col=1)
        fig2.update_layout(
            height=320, showlegend=False, margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig2, use_container_width=True)

        # Summary stats
        ec1, ec2, ec3 = st.columns(3)
        ec1.metric("Mean Abs Error",  f"{errors['abs_error'].mean():,.0f} MW")
        ec2.metric("Max Abs Error",   f"{errors['abs_error'].max():,.0f} MW")
        ec3.metric("Mean % Error",    f"{errors['pct_error'].mean():.2f}%")
    else:
        st.info("Errors computed once forecast hours have passed and actuals arrive.")

with right:
    st.subheader("🌱 Renewable Generation")
    if not actuals.empty and "generation_solar" in actuals.columns:
        fig3 = go.Figure()

        if "generation_solar" in actuals.columns:
            fig3.add_trace(go.Bar(
                x=actuals["time"], y=actuals["generation_solar"],
                name="Solar", marker_color=AMBER, opacity=0.8,
            ))
        if "generation_wind_onshore" in actuals.columns:
            fig3.add_trace(go.Scatter(
                x=actuals["time"], y=actuals["generation_wind_onshore"],
                mode="lines", name="Wind Onshore",
                line=dict(color=GREEN, width=2),
            ))

        fig3.update_layout(
            height=280, barmode="overlay",
            xaxis_title="Time (UTC)", yaxis_title="MW",
            legend=dict(orientation="h"),
            margin=dict(l=0, r=0, t=10, b=0),
            hovermode="x unified",
        )
        st.plotly_chart(fig3, use_container_width=True)

        # Renewable ratio trend
        if "renewable_ratio" in actuals.columns:
            fig3b = px.line(
                actuals.dropna(subset=["renewable_ratio"]),
                x="time", y="renewable_ratio",
                labels={"renewable_ratio": "Renewable Ratio", "time": "Time (UTC)"},
                color_discrete_sequence=[GREEN],
            )
            fig3b.update_layout(height=120, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig3b, use_container_width=True)
    else:
        st.info("Generation data not yet available.")


st.divider()

# BOTTOM ROW — Price + Weather
bl, br = st.columns(2)

with bl:
    st.subheader("💶 Day-Ahead Price")
    if not actuals.empty and "price_day_ahead" in actuals.columns:
        price_data = actuals.dropna(subset=["price_day_ahead"])
        if not price_data.empty:
            fig4 = px.line(
                price_data, x="time", y="price_day_ahead",
                labels={"price_day_ahead": "Price (€/MWh)", "time": "Time (UTC)"},
                color_discrete_sequence=[AMBER],
            )
            fig4.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig4, use_container_width=True)

            latest_price = safe_last(price_data["price_day_ahead"])
            avg_price    = price_data["price_day_ahead"].mean()
            pc1, pc2 = st.columns(2)
            pc1.metric("Latest Price", f"{latest_price:.2f} €/MWh" if latest_price is not None else "—")
            pc2.metric(f"{history_days}-Day Avg", f"{avg_price:.2f} €/MWh")
        else:
            st.info("No price data yet.")
    else:
        st.info("Price data not yet available.")

with br:
    st.subheader("🌡️ Weather (5-City Average)")
    if not actuals.empty and "temp" in actuals.columns:
        weather_data = actuals.dropna(subset=["temp"])
        if not weather_data.empty:
            # Convert K → °C for display
            weather_data = weather_data.copy()
            weather_data["temp_c"] = weather_data["temp"] - 273.15

            fig5 = make_subplots(rows=1, cols=2,
                                  subplot_titles=("Temperature (°C)", "Humidity (%)"))
            fig5.add_trace(go.Scatter(
                x=weather_data["time"], y=weather_data["temp_c"],
                mode="lines", name="Temp",
                line=dict(color=RED, width=1.5),
            ), row=1, col=1)
            if "humidity" in weather_data.columns:
                fig5.add_trace(go.Scatter(
                    x=weather_data["time"], y=weather_data["humidity"],
                    mode="lines", name="Humidity",
                    line=dict(color=BLUE, width=1.5),
                ), row=1, col=2)
            fig5.update_layout(
                height=220, showlegend=False,
                margin=dict(l=0, r=0, t=30, b=0),
            )
            st.plotly_chart(fig5, use_container_width=True)

            wc1, wc2, wc3 = st.columns(3)
            latest_weather = weather_data.iloc[-1] if not weather_data.empty else None
            wc1, wc2, wc3 = st.columns(3)
            if latest_weather is not None:
                wc1.metric("Temperature", f"{latest_weather['temp_c']:.1f} °C")
                wc2.metric("Humidity",
                           f"{latest_weather.get('humidity', 0):.0f}%"
                           if pd.notna(latest_weather.get("humidity")) else "—")
                wc3.metric("Wind Speed",
                           f"{latest_weather.get('wind_speed', 0):.1f} m/s"
                           if pd.notna(latest_weather.get("wind_speed")) else "—")
            else:
                wc1.metric("Temperature", "—")
                wc2.metric("Humidity", "—")
                wc3.metric("Wind Speed", "—")
        else:
            st.info("No weather data yet.")
    else:
        st.info("Weather data not yet available.")

st.divider()


# NEXT 24-HOUR FORECAST TABLE
st.subheader(f"🔮 Next {FORECAST_HOURS}-Hour Forecast")

if not preds.empty:
    display_preds = preds[["target_time", "predicted_load", "is_peak", "made_at"]].copy()
    display_preds["target_time"]    = display_preds["target_time"].dt.strftime("%Y-%m-%d %H:%M UTC")
    display_preds["predicted_load"] = display_preds["predicted_load"].round(0).astype(int)
    display_preds["Status"]         = display_preds["is_peak"].apply(
        lambda x: "🔴 PEAK" if x else "🟢 Normal"
    )
    display_preds = display_preds.rename(columns={
        "target_time":    "Time (UTC)",
        "predicted_load": "Predicted Load (MW)",
        "made_at":        "Forecast Made At",
    }).drop(columns=["is_peak"])

    st.dataframe(
        display_preds.style.apply(
            lambda row: ["background-color: rgba(200,16,46,0.15)"
                         if row["Status"] == "🔴 PEAK" else "" for _ in row],
            axis=1,
        ),
        use_container_width=True,
        height=400,
    )
else:
    st.info("Forecast not yet generated — wait for the scheduler to complete its first run.")


# RAW DATA TABLES
if show_raw:
    st.divider()
    st.subheader("🗄️ Raw Data")
    with st.expander("Actuals"):
        st.dataframe(actuals, use_container_width=True)
    with st.expander("Predictions"):
        st.dataframe(preds, use_container_width=True)
    with st.expander("Errors"):
        st.dataframe(errors, use_container_width=True)

# =============================================================
# PREDICTED VS ACTUAL TABLE
# =============================================================
st.subheader("📋 Predicted vs. Actual (Historical)")

if not errors.empty:
    display_errors = errors.copy()

    # Format columns for display
    display_errors["time"] = pd.to_datetime(
        display_errors["time"], utc=True
    ).dt.strftime("%Y-%m-%d %H:%M UTC")

    display_errors["actual"]      = display_errors["actual"].round(0).astype(int)
    display_errors["predicted"]   = display_errors["predicted"].round(0).astype(int)
    display_errors["abs_error"]   = display_errors["abs_error"].round(0).astype(int)
    display_errors["pct_error"]   = display_errors["pct_error"].round(2)

    # Colour code rows — red if error > 5%, green if under 2%
    def colour_row(row):
        if row["% Error"] > 5:
            return ["background-color: rgba(200,16,46,0.15)"] * len(row)
        elif row["% Error"] < 2:
            return ["background-color: rgba(76,175,80,0.15)"] * len(row)
        return [""] * len(row)

    display_errors = display_errors.rename(columns={
        "time":      "Hour (UTC)",
        "actual":    "Actual (MW)",
        "predicted": "Predicted (MW)",
        "abs_error": "Abs Error (MW)",
        "pct_error": "% Error",
    }).sort_values("Hour (UTC)", ascending=False)

    st.dataframe(
        display_errors.style.apply(colour_row, axis=1),
        use_container_width=True,
        height=400,
    )

    # Summary below the table
    tc1, tc2, tc3, tc4 = st.columns(4)
    tc1.metric("Total Hours Tracked", f"{len(errors):,}")
    tc2.metric("Avg Error",           f"{errors['abs_error'].mean():,.0f} MW")
    tc3.metric("Best Hour",           f"{errors['abs_error'].min():,.0f} MW")
    tc4.metric("Worst Hour",          f"{errors['abs_error'].max():,.0f} MW")

else:
    st.info(
        "No completed forecast hours yet — this table fills in automatically "
        "once a predicted hour has passed and the actual value has arrived from ENTSO-E. "
        "Check back in 1–2 hours."
    )

st.divider()