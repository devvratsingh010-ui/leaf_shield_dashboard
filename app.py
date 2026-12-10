from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor
import streamlit as st

# ---------------------------------------
# PAGE CONFIGURATION (must be first Streamlit command)
# ---------------------------------------
st.set_page_config(
    page_title="Leaf Shield Dashboard", page_icon="🍃", layout="wide"
)

# ---------------------------------------
# CUSTOM DESIGN
# ---------------------------------------
st.markdown(
    """
<style>
.stApp {
    background: linear-gradient(135deg, #f4f8f1, #e8f1e5);
    color: #263b2b;
    font-family: 'Segoe UI', sans-serif;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}
h1 { color: #174d32 !important; font-size: 38px !important; font-weight: 800 !important; }
h2, h3 { color: #286442 !important; font-weight: 700 !important; }
p, label { color: #405b47; }
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #ffffff, #edf5eb);
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #d2e4d2;
    box-shadow: 0 4px 12px rgba(34, 80, 45, 0.08);
}
[data-testid="stMetricLabel"] { color: #54745a !important; font-weight: 600; }
[data-testid="stMetricValue"] { color: #17643b !important; font-weight: 800; }
.stButton > button, .stDownloadButton > button, button[kind="primary"] {
    background: linear-gradient(135deg, #237548, #14532d);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 600;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #0f4025;
    color: white;
}
.stTabs [data-baseweb="tab-list"] { gap: 10px; border-bottom: 2px solid #c8ddc9; }
.stTabs [data-baseweb="tab"] {
    background-color: #e2eee0;
    border-radius: 9px 9px 0 0;
    padding: 10px 16px;
    color: #245b37;
    font-weight: 600;
}
.stTabs [aria-selected="true"] { background-color: #1d633c !important; color: white !important; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #173f2b, #245b3b); }
[data-testid="stSidebar"] * { color: white !important; }
.stTextInput input, .stNumberInput input, .stDateInput input {
    border-radius: 9px;
    border: 1px solid #b9d3bb;
}
[data-testid="stDataFrame"] { border: 1px solid #c8ddc9; border-radius: 12px; }
hr { border-color: #c8ddc9; }
[data-testid="stAlert"],
[data-testid="stAlert"] > div,
div[role="alert"] {
    border-radius: 12px !important;
    background-color: #e4f2e6 !important;
    border: 1px solid #a8cfa9 !important;
    color: #14452b !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
div[role="alert"] p,
div[role="alert"] span {
    color: #14452b !important;
    font-weight: 500 !important;
}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<h1 style="text-align:center;">🍃 LEAF SHIELD</h1>
<p style="text-align:center; font-size:17px; color:#52745a;">
Smart Leaf-Based Soil Erosion Monitoring, Analysis & Prediction System
</p>
""",
    unsafe_allow_html=True,
)
st.write(
    "A data-driven dashboard to study how fallen leaves affect soil erosion, "
    "surface runoff and soil moisture retention."
)

# ---------------------------------------
# DATA STORAGE & COLUMN MAPPING
# ---------------------------------------
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
DATA_FILE = DATA_DIR / "leaf_shield_trials.csv"

COLUMNS = [
    "Trial ID",
    "Date",
    "Rainfall (mm/hr)",
    "Slope (degrees)",
    "Leaf Coverage (%)",
    "Barrier Type",
    "Runoff Volume (mL)",
    "Soil Moisture (%)",
    "Turbidity Voltage (V)",
    "Soil Loss (g)",
    "Data Source",
]

SNAKE_TO_DISPLAY = {
    "trial_id": "Trial ID",
    "experiment_date": "Date",
    "rainfall_intensity_mm_hr": "Rainfall (mm/hr)",
    "slope_angle_deg": "Slope (degrees)",
    "leaf_coverage_pct": "Leaf Coverage (%)",
    "barrier_type": "Barrier Type",
    "runoff_volume_ml": "Runoff Volume (mL)",
    "relative_soil_moisture_pct": "Soil Moisture (%)",
    "turbidity_analog_voltage_v": "Turbidity Voltage (V)",
    "soil_carried_by_runoff_g": "Soil Loss (g)",
    "data_source": "Data Source",
}

CONDITION_FEATURES = [
    "Rainfall (mm/hr)",
    "Slope (degrees)",
    "Leaf Coverage (%)",
]

FEATURES = [
    "Rainfall (mm/hr)",
    "Slope (degrees)",
    "Leaf Coverage (%)",
    "Runoff Volume (mL)",
    "Soil Moisture (%)",
    "Turbidity Voltage (V)",
]
TARGET = "Soil Loss (g)"


def normalize_columns(raw_df: pd.DataFrame) -> pd.DataFrame:
  df_norm = raw_df.copy()
  df_norm.columns = df_norm.columns.str.strip()
  df_norm = df_norm.rename(columns=SNAKE_TO_DISPLAY)
  return df_norm


def load_data():
  if DATA_FILE.exists():
    loaded = normalize_columns(pd.read_csv(DATA_FILE))
    for col in COLUMNS:
      if col not in loaded.columns:
        loaded[col] = np.nan
    return loaded[COLUMNS]
  return pd.DataFrame(columns=COLUMNS)


def save_data(df_to_save):
  df_to_save.to_csv(DATA_FILE, index=False)


if "trials" not in st.session_state:
  st.session_state.trials = load_data()


# ---------------------------------------
# DEMONSTRATION DATA
# ---------------------------------------
def generate_demo_data():
  rng = np.random.default_rng(42)
  rows = []
  coverage_levels = [0, 25, 50, 75, 100]

  for i in range(40):
    cover = coverage_levels[i % len(coverage_levels)]
    rainfall = float(rng.uniform(30, 90))
    slope = float(rng.uniform(5, 30))
    protection = 1 - 0.85 * (1 - np.exp(-0.04 * cover))
    runoff = max(10, rainfall * 18 * protection + rng.normal(0, 15))
    moisture = float(np.clip(20 + cover * 0.28 + rng.normal(0, 2), 0, 100))
    turbidity = float(np.clip(4.2 - protection * 2 + rng.normal(0, 0.15), 0, 5))
    soil_loss = max(
        0.1,
        1.5 * rainfall**0.8 * np.sin(np.radians(slope)) * protection
        + rng.normal(0, 2),
    )
    rows.append({
        "Trial ID": f"DEMO-{i+1:02d}",
        "Date": str(date.today()),
        "Rainfall (mm/hr)": round(rainfall, 1),
        "Slope (degrees)": round(slope, 1),
        "Leaf Coverage (%)": cover,
        "Barrier Type": "Leaf Barrier",
        "Runoff Volume (mL)": round(runoff, 2),
        "Soil Moisture (%)": round(moisture, 2),
        "Turbidity Voltage (V)": round(turbidity, 3),
        "Soil Loss (g)": round(soil_loss, 2),
        "Data Source": "Simulated",
    })
  return pd.DataFrame(rows, columns=COLUMNS)


# ---------------------------------------
# SIDEBAR
# ---------------------------------------
st.sidebar.title("🍃 Leaf Shield Controls")
st.sidebar.write("Dashboard Settings")

uploaded_file = st.sidebar.file_uploader(
    "Upload Your Experiment CSV", type=["csv"]
)
if uploaded_file is not None:
  if st.sidebar.button("Load Uploaded CSV", type="primary"):
    try:
      new_df = normalize_columns(pd.read_csv(uploaded_file))
      new_df = new_df.dropna(how="all")
      missing_cols = [c for c in COLUMNS if c not in new_df.columns]
      if missing_cols:
        st.sidebar.error(f"Missing columns: {', '.join(missing_cols)}")
      else:
        st.session_state.trials = new_df[COLUMNS]
        save_data(st.session_state.trials)
        st.sidebar.success(f"Loaded {len(new_df)} experiments from CSV!")
        st.rerun()
    except Exception as e:
      st.sidebar.error(f"Error reading CSV: {e}")

st.sidebar.markdown("---")

if st.sidebar.button("Load Demonstration Data"):
  st.session_state.trials = generate_demo_data()
  save_data(st.session_state.trials)
  st.sidebar.success("Demo data loaded.")
  st.rerun()

if st.sidebar.button("Clear All Data"):
  st.session_state.trials = pd.DataFrame(columns=COLUMNS)
  if DATA_FILE.exists():
    DATA_FILE.unlink()
  st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption(
    "AI/ML models train from the experiment records currently stored in this"
    " dashboard."
)

# ---------------------------------------
# NAVIGATION
# ---------------------------------------
overview, experiment, analysis, ml_page, records = st.tabs([
    "📊 Overview",
    "📝 Add Experiment",
    "📈 Analysis",
    "🤖 AI & ML Prediction",
    "📁 Trial Records",
])

df = st.session_state.trials.copy()

for col in FEATURES + [TARGET]:
  if col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")


# =======================================
# 1. OVERVIEW
# =======================================
with overview:
  st.header("Experiment Overview")

  if df.empty:
    st.info(
        "No experiment data available. Add an experiment or load demonstration"
        " data."
    )
  else:
    st.subheader("Experiment Summary")
    col1, col2 = st.columns(2)
    with col1:
      st.metric("Total Experiments", len(df))
    with col2:
      sources = df["Data Source"].dropna().unique()
      st.metric(
          "Data Type", ", ".join(sources) if len(sources) else "Not specified"
      )

    st.divider()
    left, right = st.columns(2)
    with left:
      st.subheader("Soil Loss vs Leaf Coverage")
      st.line_chart(df.groupby("Leaf Coverage (%)")[TARGET].mean())
    with right:
      st.subheader("Runoff vs Leaf Coverage")
      st.line_chart(
          df.groupby("Leaf Coverage (%)")["Runoff Volume (mL)"].mean()
      )

    if any(s in ["Simulated", "synthetic"] for s in sources):
      st.warning(
          "This dataset includes simulated/synthetic values. "
          "Do not report them as physical laboratory measurements."
      )


# =======================================
# 2. ADD EXPERIMENT
# =======================================
with experiment:
  st.header("Enter Experiment Details")
  st.write("Enter the readings collected during your Leaf Shield experiment.")
  with st.form("experiment_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
      trial_id = st.text_input("Trial ID", value=f"TRIAL-{len(df)+1:03d}")
      trial_date = st.date_input("Experiment Date", value=date.today())
      rainfall = st.number_input(
          "Rainfall Intensity (mm/hr)", min_value=0.0, value=50.0
      )
    with col2:
      slope = st.number_input(
          "Slope Angle (degrees)", min_value=0.0, max_value=90.0, value=15.0
      )
      coverage = st.slider("Leaf Coverage (%)", 0, 100, 50)
      barrier = st.selectbox(
          "Barrier Type",
          ["Bare Soil", "Leaf Barrier", "Composite Barrier", "Other"],
      )
    with col3:
      runoff = st.number_input(
          "Runoff Volume (mL)", min_value=0.0, value=250.0
      )
      moisture = st.number_input(
          "Relative Soil Moisture (%)",
          min_value=0.0,
          max_value=100.0,
          value=45.0,
      )
      turbidity = st.number_input(
          "Turbidity Analog Voltage (V)",
          min_value=0.0,
          max_value=5.0,
          value=2.5,
          step=0.01,
      )
    soil_loss = st.number_input(
        "Soil Carried by Runoff (g)", min_value=0.0, value=5.0
    )
    submit = st.form_submit_button("Save Experiment", type="primary")

    if submit:
      if not trial_id.strip():
        st.error("Please enter a Trial ID.")
      elif (
          not df.empty and trial_id.strip() in df["Trial ID"].astype(str).values
      ):
        st.error("This Trial ID already exists.")
      else:
        new_data = {
            "Trial ID": trial_id.strip(),
            "Date": str(trial_date),
            "Rainfall (mm/hr)": rainfall,
            "Slope (degrees)": slope,
            "Leaf Coverage (%)": coverage,
            "Barrier Type": barrier,
            "Runoff Volume (mL)": runoff,
            "Soil Moisture (%)": moisture,
            "Turbidity Voltage (V)": turbidity,
            "Soil Loss (g)": soil_loss,
            "Data Source": "Measured",
        }
        updated = pd.concat(
            [st.session_state.trials, pd.DataFrame([new_data])],
            ignore_index=True,
        )
        st.session_state.trials = updated
        save_data(updated)
        st.success("Experiment saved successfully!")
        st.rerun()


# =======================================
# 3. DATA ANALYSIS
# =======================================
with analysis:
  st.header("Data Analysis")
  valid_df = df.dropna(subset=[TARGET, "Leaf Coverage (%)"])
  if valid_df.empty:
    st.info("Add experiment data to view analysis.")
  else:
    st.subheader("Compare Measurements")
    selected = st.selectbox(
        "Select Parameter",
        [
            TARGET,
            "Runoff Volume (mL)",
            "Soil Moisture (%)",
            "Turbidity Voltage (V)",
        ],
    )
    st.bar_chart(valid_df.groupby("Leaf Coverage (%)")[selected].mean())
    st.divider()
    st.subheader("Erosion Reduction Analysis")
    bare = valid_df.loc[valid_df["Leaf Coverage (%)"] == 0, TARGET].dropna()
    if not bare.empty and bare.mean() > 0:
      summary = (
          valid_df.groupby("Leaf Coverage (%)")[TARGET]
          .mean()
          .to_frame("Average Soil Loss (g)")
      )
      summary["Erosion Reduction (%)"] = (
          1 - summary["Average Soil Loss (g)"] / bare.mean()
      ) * 100
      st.dataframe(summary.round(2), use_container_width=True)
    else:
      st.warning(
          "Add a 0% leaf coverage experiment with a positive soil-loss value to"
          " calculate erosion reduction."
      )


# =======================================
# 4. AI & MACHINE LEARNING
# =======================================
with ml_page:
  st.header("🤖 AI & ML Soil Loss Prediction & Leaf Coverage Optimizer")
  st.write(
      "Predict soil loss under given environmental conditions, find the"
      " minimum leaf coverage needed for maximum erosion reduction, and"
      " compare three regression models across all experimental sensors."
  )

  clean_df = df.copy()
  if "Data Source" in clean_df.columns:
    clean_df = clean_df[
        clean_df["Data Source"].astype(str) != "screenshot_example_unverified"
    ]

  ml_df = (
      clean_df[FEATURES + [TARGET]].replace([np.inf, -np.inf], np.nan).dropna()
  )
  cond_df = (
      clean_df[CONDITION_FEATURES + [TARGET]]
      .replace([np.inf, -np.inf], np.nan)
      .dropna()
  )
  cond_df = cond_df[cond_df[TARGET] > 0]

  if len(ml_df) < 8 or len(cond_df) < 8:
    st.warning(
        "At least 8 complete experiment records are required to train and"
        f" compare the models. Currently available: {len(ml_df)}. You can"
        " upload your CSV or load demonstration data to explore the feature."
    )
  else:
    # -------------------------------------------------
    # SECTION 1: CONDITION-BASED SOIL LOSS & OPTIMAL LEAF COVERAGE
    # -------------------------------------------------
    st.subheader("1. Minimum Leaf Coverage & Condition-Based Predictor")
    st.caption(
        "Estimates soil loss using only pre-rain site conditions (Rainfall,"
        " Slope, Leaf Coverage) and finds where the Soil Loss vs. Leaf Coverage"
        " curve flattens parallel to the horizontal axis."
    )

    X_cond = cond_df[CONDITION_FEATURES]
    y_cond = cond_df[TARGET]

    decay_model = make_pipeline(
        PolynomialFeatures(degree=2), Ridge(alpha=1.0)
    )
    decay_model.fit(X_cond, np.log(y_cond))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
      in_rain = st.number_input(
          "Rainfall Intensity (mm/hr)",
          min_value=1.0,
          max_value=300.0,
          value=60.0,
          key="opt_rain",
      )
    with c2:
      in_slope = st.number_input(
          "Slope Angle (degrees)",
          min_value=0.0,
          max_value=60.0,
          value=20.0,
          key="opt_slope",
      )
    with c3:
      in_cov = st.slider(
          "Current Leaf Coverage (%)", 0, 100, 25, key="opt_cov"
      )
    with c4:
      slope_tol = st.slider(
          "Plateau Sensitivity (%)",
          min_value=0.1,
          max_value=2.0,
          value=0.5,
          step=0.1,
          help=(
              "Lower % = stricter flatness (requires curve to become closer to"
              " completely parallel to the Leaf Coverage axis)."
          ),
      )

    query_df = pd.DataFrame(
        [{
            "Rainfall (mm/hr)": in_rain,
            "Slope (degrees)": in_slope,
            "Leaf Coverage (%)": in_cov,
        }],
        columns=CONDITION_FEATURES,
    )
    pred_current_loss = float(np.exp(decay_model.predict(query_df)[0]))

    coverage_grid = np.linspace(0, 100, 101)
    sweep_df = pd.DataFrame({
        "Rainfall (mm/hr)": in_rain,
        "Slope (degrees)": in_slope,
        "Leaf Coverage (%)": coverage_grid,
    })
    loss_curve = np.exp(decay_model.predict(sweep_df))

    bare_loss = float(loss_curve[0])
    min_possible_loss = float(loss_curve[-1])
    total_reducible = max(bare_loss - min_possible_loss, 1e-9)

    marginal_reduction = -np.gradient(loss_curve, coverage_grid)
    peak_idx = int(np.argmax(marginal_reduction))
    achieved_fraction = (bare_loss - loss_curve) / total_reducible
    flat_threshold = (slope_tol / 100.0) * total_reducible

    flat_indices = np.where(
        (marginal_reduction[peak_idx:] <= flat_threshold)
        & (achieved_fraction[peak_idx:] >= 0.80)
    )[0]

    if len(flat_indices) > 0:
      optimal_cov = float(coverage_grid[peak_idx + flat_indices[0]])
    else:
      idx_90 = np.where(achieved_fraction >= 0.90)[0]
      optimal_cov = float(coverage_grid[idx_90[0]]) if len(idx_90) > 0 else 85.0

    optimal_loss = float(np.interp(optimal_cov, coverage_grid, loss_curve))
    reduction_at_opt = (
        ((bare_loss - optimal_loss) / bare_loss) * 100 if bare_loss > 0 else 0.0
    )

    m1, m2, m3 = st.columns(3)
    m1.metric(
        f"Predicted Soil Loss ({in_cov}% Cover)",
        f"{pred_current_loss:.3f} g",
        delta=(
            f"{((pred_current_loss - bare_loss)/bare_loss)*100:.1f}% vs bare"
            " soil"
            if bare_loss > 0
            else None
        ),
        delta_color="inverse",
    )
    m2.metric(
        "Min Leaf Coverage for Max Reduction",
        f"{optimal_cov:.0f}%",
        delta=f"Cuts erosion by {reduction_at_opt:.1f}%",
        delta_color="normal",
    )
    m3.metric(
        f"Soil Loss at {optimal_cov:.0f}% Optimal Cover",
        f"{optimal_loss:.3f} g",
        delta=f"Bare soil (0%): {bare_loss:.3f} g",
        delta_color="inverse",
    )

    curve_chart_df = pd.DataFrame(
        {
            "Predicted Soil Loss (g)": loss_curve,
            f"Optimal Plateau Threshold ({optimal_cov:.0f}%)": [
                optimal_loss if c >= optimal_cov else np.nan
                for c in coverage_grid
            ],
        },
        index=pd.Index(coverage_grid, name="Leaf Coverage (%)"),
    )

    st.subheader("Soil Loss vs. Leaf Coverage Curve (Plateau Detection)")
    st.line_chart(curve_chart_df)
    st.success(
        f"**Optimal Leaf Coverage Result:** For **{in_rain:.0f} mm/hr**"
        f" rainfall on a **{in_slope:.0f}°** slope, applying"
        f" **{optimal_cov:.0f}% leaf coverage** reduces soil loss from"
        f" **{bare_loss:.3f} g** to **{optimal_loss:.3f} g**"
        f" ({reduction_at_opt:.1f}% reduction). Beyond **{optimal_cov:.0f}%**,"
        " the curve becomes nearly parallel to the Leaf Coverage axis."
    )

    st.divider()

    # -------------------------------------------------
    # SECTION 2: MULTI-MODEL COMPARISON & FULL SENSOR PREDICTION
    # -------------------------------------------------
    st.subheader("2. Multi-Model Comparison (Linear Regression, Decision Tree & Random Forest)")
    st.info(
        "The models below use rainfall, slope, leaf coverage, runoff, soil"
        " moisture and turbidity voltage to estimate soil loss and compare"
        " algorithm accuracy."
    )

    X = ml_df[FEATURES]
    y = ml_df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=4, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, max_depth=5, random_state=42
        ),
    }

    trained_models = {}
    score_rows = []
    prediction_columns = {}

    for name, model in models.items():
      model.fit(X_train, y_train)
      predictions = model.predict(X_test)
      trained_models[name] = model
      prediction_columns[name] = predictions
      score_rows.append({
          "Model": name,
          "MAE (g)": mean_absolute_error(y_test, predictions),
          "RMSE (g)": np.sqrt(mean_squared_error(y_test, predictions)),
          "R² Score": (
              r2_score(y_test, predictions) if len(y_test) >= 2 else np.nan
          ),
      })

    scores = pd.DataFrame(score_rows).set_index("Model")
    st.subheader("Model Performance on Test Data")
    st.caption(
        "MAE and RMSE are in grams. Lower values generally indicate smaller"
        " prediction errors. R² closer to 1 is generally better."
    )
    st.dataframe(scores.round(3), use_container_width=True)

    best_model_name = scores["MAE (g)"].idxmin()
    st.success(f"Lowest test MAE on this split: {best_model_name}")
    st.caption(
        "This is a small-data demonstration split, not proof that one model"
        " will perform best on future experiments. With a small dataset, scores"
        " can change substantially when new trials are added."
    )

    comparison = pd.DataFrame(
        {"Actual Soil Loss (g)": y_test.to_numpy(), **prediction_columns},
        index=y_test.index,
    ).sort_index()
    st.subheader("Actual vs Predicted Soil Loss")
    st.line_chart(comparison)

    st.divider()
    st.subheader("Predict Soil Loss for a New Trial (All 3 Models)")
    st.write(
        "Enter full experimental conditions below. The same inputs will be"
        " passed to all three trained models."
    )
    p1, p2, p3 = st.columns(3)
    with p1:
      p_rain = st.number_input(
          "Prediction: Rainfall (mm/hr)",
          min_value=0.0,
          value=50.0,
          key="p_rain",
      )
      p_slope = st.number_input(
          "Prediction: Slope (degrees)",
          min_value=0.0,
          max_value=90.0,
          value=15.0,
          key="p_slope",
      )
    with p2:
      p_cover = st.slider(
          "Prediction: Leaf Coverage (%)", 0, 100, 50, key="p_cover"
      )
      p_runoff = st.number_input(
          "Prediction: Runoff Volume (mL)",
          min_value=0.0,
          value=250.0,
          key="p_runoff",
      )
    with p3:
      p_moisture = st.number_input(
          "Prediction: Soil Moisture (%)",
          min_value=0.0,
          max_value=100.0,
          value=45.0,
          key="p_moisture",
      )
      p_turbidity = st.number_input(
          "Prediction: Turbidity Voltage (V)",
          min_value=0.0,
          max_value=5.0,
          value=2.5,
          step=0.01,
          key="p_turbidity",
      )

    input_row = pd.DataFrame(
        [{
            "Rainfall (mm/hr)": p_rain,
            "Slope (degrees)": p_slope,
            "Leaf Coverage (%)": p_cover,
            "Runoff Volume (mL)": p_runoff,
            "Soil Moisture (%)": p_moisture,
            "Turbidity Voltage (V)": p_turbidity,
        }],
        columns=FEATURES,
    )

    prediction_results = []
    for name, model in trained_models.items():
      value = float(model.predict(input_row)[0])
      prediction_results.append((name, value))

    result_cols = st.columns(3)
    for col, (name, value) in zip(result_cols, prediction_results):
      col.metric(name, f"{value:.2f} g")

    st.caption(
        "Predictions are estimates, not measured soil loss. Do not interpret"
        " negative model outputs as physically possible soil loss; they"
        " indicate model error and should be treated as zero or investigated."
    )

    with st.expander("How the models work"):
      st.markdown("""
            - **Log-Polynomial Ridge Regression (Section 1):** Models smooth exponential erosion decay across leaf coverage percentages to locate the flat plateau threshold.
            - **Linear Regression (Section 2):** Fits a linear relationship between all 6 input measurements and soil loss.
            - **Decision Tree Regressor (Section 2):** Learns a sequence of feature-based splits to estimate soil loss.
            - **Random Forest Regressor (Section 2):** Combines predictions from many decision trees to produce an ensemble estimate.
            """)


# =======================================
# 5. TRIAL RECORDS
# =======================================
with records:
  st.header("Experiment Records")
  if df.empty:
    st.info("No experiment records available.")
  else:
    st.dataframe(
        st.session_state.trials, use_container_width=True, hide_index=True
    )
    csv = st.session_state.trials.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Experiment Data (CSV)",
        data=csv,
        file_name="leaf_shield_results.csv",
        mime="text/csv",
    )

# ---------------------------------------
# FOOTER
# ---------------------------------------
st.divider()
st.caption("LEAF SHIELD | Climate, Water and Environment Project")
st.caption(
    "Note: Soil moisture is a relative percentage unless properly calibrated."
    " Turbidity voltage is not a direct measurement of soil mass. Soil loss"
    " should be measured using dried sediment. ML predictions are estimates"
    " and require sufficient real experimental data for meaningful validation."
)
