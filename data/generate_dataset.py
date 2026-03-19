"""
FitPulse - Dataset Generator
Generates realistic synthetic fitness watch data with injected anomalies
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os

np.random.seed(42)

def generate_fitness_data(days=60, freq_minutes=5):
    """Generate realistic fitness watch time-series data with anomalies."""
    
    start = datetime(2024, 1, 1, 0, 0, 0)
    periods = (days * 24 * 60) // freq_minutes
    timestamps = [start + timedelta(minutes=i * freq_minutes) for i in range(periods)]
    
    records = []
    anomaly_flags = []
    anomaly_types = []

    for i, ts in enumerate(timestamps):
        hour = ts.hour
        day_of_week = ts.weekday()
        is_weekend = day_of_week >= 5

        # --- Heart Rate (bpm) ---
        # Base: ~70 bpm resting, higher during day
        if 6 <= hour < 9:      # Morning
            base_hr = 80 + np.random.normal(0, 5)
        elif 9 <= hour < 18:   # Active hours
            base_hr = 90 + np.random.normal(0, 10)
        elif 18 <= hour < 22:  # Evening
            base_hr = 85 + np.random.normal(0, 8)
        else:                  # Sleep
            base_hr = 58 + np.random.normal(0, 4)

        if is_weekend and 10 <= hour < 16:
            base_hr += 10  # More active on weekends

        # --- Steps (per 5 min interval) ---
        if 7 <= hour < 9 or 17 <= hour < 19:   # Commute
            base_steps = int(np.random.poisson(200))
        elif 9 <= hour < 17:                    # Work hours
            base_steps = int(np.random.poisson(50))
        elif 19 <= hour < 22:                   # Evening walk
            base_steps = int(np.random.poisson(150))
        elif 0 <= hour < 6 or hour >= 23:       # Sleep
            base_steps = 0
        else:
            base_steps = int(np.random.poisson(80))

        # --- Sleep (binary: 1=sleeping) ---
        sleeping = 1 if (hour >= 23 or hour < 6) else 0

        # --- SpO2 (oxygen saturation %) ---
        spo2 = np.clip(np.random.normal(97.5, 0.5), 94, 100)

        # --- Calories burned ---
        calories = base_hr * 0.05 + base_steps * 0.04 + np.random.normal(0, 0.5)

        # ---- INJECT ANOMALIES ----
        is_anomaly = 0
        atype = "normal"

        # Tachycardia spike (~2% chance during non-sleep)
        if not sleeping and np.random.random() < 0.02:
            base_hr = np.random.uniform(130, 160)
            is_anomaly = 1
            atype = "tachycardia"

        # Bradycardia during active hours (~1%)
        elif not sleeping and hour in range(9, 18) and np.random.random() < 0.01:
            base_hr = np.random.uniform(35, 48)
            is_anomaly = 1
            atype = "bradycardia"

        # Burst of steps during supposed sleep (~1.5%)
        elif sleeping and np.random.random() < 0.015:
            base_steps = int(np.random.uniform(300, 600))
            is_anomaly = 1
            atype = "sleep_disturbance_steps"

        # Low SpO2 drop (~1%)
        elif np.random.random() < 0.01:
            spo2 = np.random.uniform(88, 93)
            is_anomaly = 1
            atype = "low_spo2"

        # Unusually low activity during expected active hours
        elif 10 <= hour < 16 and not is_weekend and np.random.random() < 0.01:
            base_steps = 0
            base_hr = np.random.uniform(48, 55)
            is_anomaly = 1
            atype = "inactivity_anomaly"

        heart_rate = max(30, round(base_hr + np.random.normal(0, 1.5), 1))
        steps = max(0, base_steps)

        records.append({
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "heart_rate_bpm": heart_rate,
            "steps": steps,
            "sleeping": sleeping,
            "spo2_pct": round(spo2, 1),
            "calories_burned": round(max(0, calories), 2),
            "hour": hour,
            "day_of_week": day_of_week,
            "is_weekend": int(is_weekend),
        })
        anomaly_flags.append(is_anomaly)
        anomaly_types.append(atype)

    df = pd.DataFrame(records)
    df["is_anomaly"] = anomaly_flags
    df["anomaly_type"] = anomaly_types

    return df


def generate_daily_summary(df):
    """Aggregate to daily sleep summary."""
    df["date"] = pd.to_datetime(df["timestamp"]).dt.date
    daily = df.groupby("date").agg(
        avg_hr=("heart_rate_bpm", "mean"),
        max_hr=("heart_rate_bpm", "max"),
        min_hr=("heart_rate_bpm", "min"),
        total_steps=("steps", "sum"),
        sleep_periods=("sleeping", "sum"),
        avg_spo2=("spo2_pct", "mean"),
        total_calories=("calories_burned", "sum"),
        anomaly_count=("is_anomaly", "sum"),
    ).reset_index()
    daily["sleep_hours"] = (daily["sleep_periods"] * 5 / 60).round(2)
    daily.drop("sleep_periods", axis=1, inplace=True)
    return daily


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    print("🏃 Generating fitness watch data (60 days, 5-min intervals)...")
    df = generate_fitness_data(days=60)
    df.to_csv("data/fitness_data_raw.csv", index=False)
    print(f"   ✅ Raw data: {len(df)} records → data/fitness_data_raw.csv")

    daily = generate_daily_summary(df)
    daily.to_csv("data/fitness_data_daily.csv", index=False)
    print(f"   ✅ Daily summary: {len(daily)} days → data/fitness_data_daily.csv")

    # Save sample as JSON too
    sample_json = df.head(200).to_dict(orient="records")
    with open("data/fitness_data_sample.json", "w") as f:
        json.dump(sample_json, f, indent=2)
    print(f"   ✅ JSON sample → data/fitness_data_sample.json")

    anomaly_count = df["is_anomaly"].sum()
    print(f"\n📊 Dataset Stats:")
    print(f"   Total records   : {len(df)}")
    print(f"   Anomalies injected: {anomaly_count} ({anomaly_count/len(df)*100:.1f}%)")
    print(f"   Anomaly types   : {df['anomaly_type'].value_counts().to_dict()}")
