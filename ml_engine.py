import os
import math
import joblib
import requests
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


FEATURES = ["rain_mm_hr", "slope_deg", "cover_pct", "is_composite"]
TARGET = "soil_loss_g"


def generate_seed_dataset(filepath: str = "data/seed_trials.csv", n_samples: int = 120) -> pd.DataFrame:
    """
    Generates a physics-calibrated synthetic dataset aligned with RUSLE and
    literature curves (saturation plateau beyond ~75% cover) for initial prototyping.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    rng = np.random.default_rng(42)

    tiers = [0, 25, 50, 75, 100]
    rows = []
    for i in range(n_samples):
        cover = int(rng.choice(tiers))
        rain = round(float(rng.uniform(25.0, 100.0)), 1)     # mm/hr
        slope = round(float(rng.uniform(5.0, 30.0)), 1)      # degrees
        is_comp = 0 if cover == 0 else int(rng.choice([0, 1]))

        # RUSLE-like bare soil loss model for lab tray
        bare_loss = 1.8 * (rain ** 1.08) * (math.sin(math.radians(slope)) ** 0.92)

        # Exponential C-factor decay (levels off past 75% cover)
        comp_bonus = 0.05 if is_comp == 1 else 0.0
        c_factor = 1.0 - (0.90 + comp_bonus) * (1.0 - math.exp(-0.043 * cover))
        soil_loss = max(1.5, bare_loss * c_factor + rng.normal(0, 4.5))

        runoff_ml = max(50.0, (rain * 18.0) * (0.45 + 0.55 * c_factor) + rng.normal(0, 25.0))
        moisture_pct = min(65.0, 18.0 + (cover * 0.28) + (is_comp * 4.5) + rng.normal(0, 2.0))
        peak_ntu = max(15.0, min(2800.0, soil_loss * 7.5 + rng.normal(0, 25.0)))

        rows.append({
            "trial_id": f"SEED-{i+1:03d}",
            "rain_mm_hr": rain,
            "slope_deg": slope,
            "cover_pct": cover,
            "is_composite": is_comp,
            "peak_turbidity_ntu": round(peak_ntu, 1),
            "moisture_retained_pct": round(moisture_pct, 2),
            "runoff_ml": round(runoff_ml, 1),
            "soil_loss_g": round(soil_loss, 2),
            "data_source": "synthetic_seed",
        })

    df = pd.DataFrame(rows)
    df.to_csv(filepath, index=False)
    return df


def load_all_trials(seed_path="data/seed_trials.csv", lab_path="data/lab_trials.csv", include_seed=True) -> pd.DataFrame:
    frames = []
    if include_seed:
        if not os.path.exists(seed_path):
            generate_seed_dataset(seed_path)
        frames.append(pd.read_csv(seed_path))
    if os.path.exists(lab_path):
        frames.append(pd.read_csv(lab_path))

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def train_and_evaluate(df: pd.DataFrame):
    """Trains Linear Regression, Decision Tree, and Random Forest regressors."""
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=120, random_state=42),
    }

    metrics = []
    trained = {}
    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        trained[name] = model
        predictions[name] = y_pred

        metrics.append({
            "Model": name,
            "R2 Score": round(r2_score(y_test, y_pred), 4),
            "RMSE (g)": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 2),
            "MAE (g)": round(mean_absolute_error(y_test, y_pred), 2),
        })

    metrics_df = pd.DataFrame(metrics).sort_values("R2 Score", ascending=False)
    best_name = metrics_df.iloc[0]["Model"]

    os.makedirs("models", exist_ok=True)
    joblib.dump(trained[best_name], "models/best_soil_loss_model.joblib")

    return metrics_df, trained, best_name, X_test, y_test, predictions


def recommend_min_coverage(
    model,
    rain_mm_hr: float,
    slope_deg: float,
    is_composite: int = 1,
    target_reduction_pct: float = 80.0,
):
    """
    Sweeps leaf coverage from 0% to 100% to find the minimum effective coverage
    that meets the erosion reduction target without wasting biomass.
    """
    cover_range = np.arange(0, 101, 1)
    sweep_df = pd.DataFrame({
        "rain_mm_hr": rain_mm_hr,
        "slope_deg": slope_deg,
        "cover_pct": cover_range,
        "is_composite": is_composite,
    })
    preds = np.maximum(0.0, model.predict(sweep_df[FEATURES]))
    sweep_df["predicted_soil_loss_g"] = np.round(preds, 2)

    bare_loss = float(sweep_df.loc[sweep_df["cover_pct"] == 0, "predicted_soil_loss_g"].iloc[0])
    if bare_loss <= 0:
        bare_loss = 1.0

    sweep_df["reduction_pct"] = np.round(((bare_loss - sweep_df["predicted_soil_loss_g"]) / bare_loss) * 100.0, 1)

    qualified = sweep_df[sweep_df["reduction_pct"] >= target_reduction_pct]
    if not qualified.empty:
        opt_row = qualified.iloc[0]
    else:
        opt_row = sweep_df.loc[sweep_df["predicted_soil_loss_g"].idxmin()]

    return int(opt_row["cover_pct"]), float(opt_row["predicted_soil_loss_g"]), float(bare_loss), sweep_df


def fetch_bengaluru_rain_forecast():
    """Fetches next 24-hour max rainfall forecast for Bengaluru via Open-Meteo (no API key needed)."""
    url = (
        "https://api.open-meteo.com/v1/forecast"
        "?latitude=12.9716&longitude=77.5946&hourly=precipitation&forecast_days=1"
    )
    try:
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        precip = resp.json()["hourly"]["precipitation"]
        return round(float(max(precip)), 1), round(float(sum(precip)), 1)
    except Exception:
        return None, None