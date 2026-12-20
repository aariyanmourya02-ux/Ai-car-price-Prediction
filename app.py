"""Streamlit Web Application — AutoValuate AI Car Price Prediction System."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import (
    FIGURES_DIR,
    OWNER_ORDER,
    PROCESSED_DATA_PATH,
    format_inr,
    format_lakhs,
)
from src.predictor import list_model_names, load_artifacts, predict_batch, predict_single
from src.visualizations import (
    make_plotly_actual_vs_pred,
    make_plotly_brand_boxplot,
    make_plotly_feature_importance,
    make_plotly_keras_history,
    make_plotly_model_comparison,
    make_plotly_overview_brand_avg,
    make_plotly_overview_fuel_donut,
    make_plotly_prediction_comparison,
    make_plotly_price_gauge,
    make_plotly_price_vs_km,
    make_plotly_price_vs_year,
)

st.set_page_config(
    page_title="AutoValuate AI — Car Price Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Luxury Dark Obsidian Glassmorphism CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Ambient obsidian radial glow background */
        .stApp {
            background:
                radial-gradient(ellipse 80% 50% at 15% 0%, rgba(99, 102, 241, 0.16), transparent 60%),
                radial-gradient(ellipse 70% 45% at 88% 10%, rgba(34, 211, 238, 0.11), transparent 55%),
                #0B0F19;
            color: #F1F5F9;
        }

        /* Tighten top padding */
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }

        /* Sleek sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0D1323 0%, #090D16 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.12);
        }
        .sidebar-brand {
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.18), rgba(34, 211, 238, 0.08));
            border: 1px solid rgba(99, 102, 241, 0.35);
            border-radius: 14px;
            padding: 1rem 1.1rem;
            margin-bottom: 1.1rem;
        }
        .sidebar-brand-title {
            font-size: 1.22rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #F8FAFC, #22D3EE);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }
        .sidebar-brand-sub {
            font-size: 0.78rem;
            color: #94A3B8;
            margin: 0.2rem 0 0 0;
            font-weight: 500;
        }
        .sidebar-status {
            background: rgba(17, 24, 39, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 12px;
            padding: 0.85rem 0.95rem;
            font-size: 0.82rem;
            color: #CBD5E1;
            line-height: 1.65;
        }
        .status-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #10B981;
            box-shadow: 0 0 8px #10B981;
            margin-right: 6px;
        }

        /* Radio nav pills */
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            border-radius: 10px;
            padding: 0.45rem 0.7rem;
            margin-bottom: 0.25rem;
            transition: all 0.18s ease;
            border: 1px solid transparent;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: rgba(99, 102, 241, 0.12);
            border-color: rgba(99, 102, 241, 0.28);
        }

        /* Hero Banner (clean title only) */
        .hero-banner {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #1E1B4B 0%, #312E81 42%, #0E7490 100%);
            border: 1px solid rgba(165, 180, 252, 0.28);
            padding: 2.0rem 2.3rem;
            border-radius: 20px;
            margin-bottom: 1.5rem;
            box-shadow:
                0 20px 45px -20px rgba(79, 70, 229, 0.55),
                inset 0 1px 0 rgba(255, 255, 255, 0.16);
        }
        .hero-banner::after {
            content: "";
            position: absolute;
            top: -50%;
            right: -12%;
            width: 360px;
            height: 360px;
            background: radial-gradient(circle, rgba(34, 211, 238, 0.26), transparent 68%);
            pointer-events: none;
        }
        .hero-banner h1 {
            position: relative;
            margin: 0;
            font-size: 2.15rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            color: #FFFFFF;
            text-shadow: 0 2px 12px rgba(0, 0, 0, 0.25);
        }

        /* Glassmorphic Dark KPI Cards */
        .kpi-card {
            position: relative;
            overflow: hidden;
            background: linear-gradient(160deg, rgba(19, 27, 46, 0.92), rgba(15, 23, 42, 0.82));
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 16px;
            padding: 1.2rem 1.3rem 1.15rem 1.3rem;
            box-shadow: 0 8px 24px -10px rgba(0, 0, 0, 0.55);
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
            margin-bottom: 0.4rem;
        }
        .kpi-card::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: linear-gradient(90deg, #6366F1, #22D3EE);
            opacity: 0.92;
        }
        .kpi-card:hover {
            transform: translateY(-3px);
            border-color: rgba(99, 102, 241, 0.5);
            box-shadow: 0 14px 30px -12px rgba(99, 102, 241, 0.35);
        }
        .kpi-label {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            margin-bottom: 0.4rem;
        }
        .kpi-value {
            font-size: 1.62rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #F8FAFC;
            line-height: 1.18;
        }
        .kpi-sub {
            font-size: 0.80rem;
            color: #22D3EE;
            margin-top: 0.35rem;
            font-weight: 600;
        }

        /* Luxury Valuation Result Card */
        .pred-card {
            position: relative;
            overflow: hidden;
            background: linear-gradient(145deg, rgba(30, 27, 75, 0.92) 0%, rgba(15, 23, 42, 0.96) 55%, rgba(8, 51, 68, 0.78) 100%);
            border: 1px solid rgba(34, 211, 238, 0.42);
            border-radius: 20px;
            padding: 1.65rem 1.7rem;
            text-align: center;
            margin-bottom: 0.9rem;
            box-shadow:
                0 18px 42px -18px rgba(34, 211, 238, 0.32),
                inset 0 1px 0 rgba(255, 255, 255, 0.12);
        }
        .pred-title {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.10em;
            color: #67E8F9;
        }
        .pred-price {
            font-size: 2.95rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            background: linear-gradient(90deg, #FFFFFF 0%, #A5F3FC 55%, #C4B5FD 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0.25rem 0 0.1rem 0;
            line-height: 1.1;
        }
        .pred-exact {
            font-size: 1.05rem;
            color: #CBD5E1;
            font-weight: 600;
            margin-bottom: 0.75rem;
        }
        .pred-meta-row {
            display: flex;
            justify-content: center;
            gap: 0.65rem;
            flex-wrap: wrap;
            margin-top: 0.4rem;
        }
        .pred-pill {
            background: rgba(15, 23, 42, 0.68);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 999px;
            padding: 0.32rem 0.85rem;
            font-size: 0.82rem;
            color: #E2E8F0;
        }
        .pred-pill b {
            color: #38BDF8;
        }

        /* Engineered Feature Chips */
        .chip-row {
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.3rem;
        }
        .info-chip {
            display: inline-flex;
            align-items: center;
            background: rgba(99, 102, 241, 0.13);
            color: #C7D2FE;
            border: 1px solid rgba(99, 102, 241, 0.32);
            padding: 0.3rem 0.78rem;
            border-radius: 999px;
            font-size: 0.80rem;
            font-weight: 600;
        }

        /* Page headings */
        .section-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #F1F5F9;
            margin: 1.15rem 0 0.6rem 0;
            padding-left: 0.75rem;
            border-left: 3px solid #6366F1;
        }

        /* Primary CTA Button */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #4F46E5 0%, #6366F1 50%, #0891B2 100%);
            border: none;
            border-radius: 12px;
            font-weight: 700;
            letter-spacing: 0.01em;
            padding: 0.62rem 1.2rem;
            box-shadow: 0 10px 24px -10px rgba(99, 102, 241, 0.75);
            transition: transform 0.16s ease, box-shadow 0.16s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 14px 28px -8px rgba(34, 211, 238, 0.55);
        }

        /* Secondary buttons (presets) */
        div.stButton > button[kind="secondary"] {
            background: rgba(17, 24, 39, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 10px;
            color: #E2E8F0;
            font-weight: 600;
            transition: all 0.16s ease;
        }
        div.stButton > button[kind="secondary"]:hover {
            border-color: #22D3EE;
            color: #22D3EE;
            background: rgba(34, 211, 238, 0.08);
        }

        /* Styled bordered containers */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(17, 24, 39, 0.62);
            border: 1px solid rgba(148, 163, 184, 0.16) !important;
            border-radius: 18px !important;
            padding: 0.4rem 0.6rem;
            box-shadow: 0 10px 30px -15px rgba(0, 0, 0, 0.55);
        }

        /* Tabs */
        button[data-baseweb="tab"] {
            border-radius: 10px 10px 0 0;
            font-weight: 600;
            color: #94A3B8;
            padding: 0.55rem 1rem;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #22D3EE;
            border-bottom-color: #22D3EE !important;
        }

        /* Expander & DataFrame polish */
        div[data-testid="stExpander"] {
            background: rgba(17, 24, 39, 0.56);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            overflow: hidden;
        }

        /* Hide Streamlit default footer/menu clutter */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading ML & Deep Learning models...")
def get_artifacts():
    return load_artifacts()


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DATA_PATH)


def render_kpi(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(text: str) -> None:
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)


def ensure_trained() -> bool:
    if not PROCESSED_DATA_PATH.exists():
        st.error(
            "Trained models and processed dataset were not found. "
            "Run `python -m src.train` from the project root first."
        )
        return False
    return True


def page_overview(meta: dict, df: pd.DataFrame) -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🚗 AutoValuate AI — Car Price Prediction System</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

    summary = meta["dataset_summary"]
    best_row = next(m for m in meta["models"] if m["model"] == meta["best_model"])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Unique Cars", f"{meta['cleaned_rows']:,}", f"Cleaned from {meta['raw_rows']:,} listings")
    with c2:
        render_kpi("Top Model", meta["best_model"], best_row["family"])
    with c3:
        render_kpi("Best Test R²", f"{best_row['r2']:.4f}", f"MAE: {format_lakhs(best_row['mae'])}")
    with c4:
        render_kpi("Median Value", format_lakhs(summary["median_price"]), f"{summary['brands_count']} brands • {summary['year_min']}–{summary['year_max']}")

    st.markdown("")
    g1, g2 = st.columns([1.35, 1.0], gap="medium")
    with g1:
        with st.container(border=True):
            st.plotly_chart(make_plotly_overview_brand_avg(df, top_n=10), width="stretch")
    with g2:
        with st.container(border=True):
            st.plotly_chart(make_plotly_overview_fuel_donut(df), width="stretch")

    section_heading("Model Leaderboard Snapshot")
    metrics_df = pd.DataFrame(meta["models"]).sort_values("r2", ascending=False).reset_index(drop=True)
    display_df = metrics_df[["model", "family", "r2", "mae", "rmse", "mape"]].copy()
    display_df["mae"] = display_df["mae"].map(format_inr)
    display_df["rmse"] = display_df["rmse"].map(format_inr)
    display_df["r2"] = display_df["r2"].map(lambda v: f"{v:.4f}")
    display_df["mape"] = display_df["mape"].map(lambda v: f"{v:.2f}%")
    display_df.columns = ["Model", "Framework", "R² Score", "MAE", "RMSE", "MAPE"]
    st.dataframe(display_df, width="stretch", hide_index=True)

    with st.expander("Preview Cleaned Dataset (First 20 Rows)"):
        st.dataframe(df.head(20), width="stretch", hide_index=True)


def _apply_preset(preset: dict, opts: dict, brand_models: dict) -> None:
    if preset["brand"] in opts["brands"]:
        st.session_state["pred_brand"] = preset["brand"]
        models = brand_models.get(preset["brand"], [preset["brand"]])
        st.session_state["pred_model"] = preset["car_model"] if preset["car_model"] in models else models[0]
    st.session_state["pred_year"] = preset["year"]
    st.session_state["pred_km"] = preset["km_driven"]
    if preset["fuel"] in opts["fuels"]:
        st.session_state["pred_fuel"] = preset["fuel"]
    if preset["transmission"] in opts["transmissions"]:
        st.session_state["pred_trans"] = preset["transmission"]
    if preset["seller_type"] in opts["seller_types"]:
        st.session_state["pred_seller"] = preset["seller_type"]
    if preset["owner"] in opts["owners"]:
        st.session_state["pred_owner"] = preset["owner"]


def page_predict(meta: dict) -> None:
    st.markdown("## 💰 Predict Used Car Price")
    st.caption("Select vehicle specs or try a quick preset to compare estimates across Scikit-learn and TensorFlow / Keras.")

    opts = meta["options"]
    brand_models = meta.get("brand_models", {})
    model_names = list_model_names()
    best_model = meta["best_model"]
    year_max = int(meta["dataset_summary"]["year_max"])
    year_min = int(meta["dataset_summary"]["year_min"])
    ordered_owners = [o for o in OWNER_ORDER if o in opts["owners"]] + [o for o in opts["owners"] if o not in OWNER_ORDER]

    # Quick-try showroom presets
    presets = {
        "🚙 Popular Hatchback": dict(brand="Maruti", car_model="Maruti Swift", year=2017, km_driven=38000, fuel="Petrol", transmission="Manual", seller_type="Individual", owner="First Owner"),
        "🚘 Mid-Size SUV": dict(brand="Hyundai", car_model="Hyundai Creta", year=2018, km_driven=28000, fuel="Diesel", transmission="Manual", seller_type="Dealer", owner="First Owner"),
        "🏎️ Luxury Sedan": dict(brand="BMW", car_model="BMW 5 Series", year=2017, km_driven=32000, fuel="Diesel", transmission="Automatic", seller_type="Dealer", owner="First Owner"),
    }

    p_cols = st.columns(3)
    for col, (label, spec) in zip(p_cols, presets.items()):
        with col:
            if st.button(label, width="stretch"):
                _apply_preset(spec, opts, brand_models)

    # Safe initial defaults
    default_brand = "Maruti" if "Maruti" in opts["brands"] else opts["brands"][0]
    st.session_state.setdefault("pred_brand", default_brand)
    st.session_state.setdefault("pred_year", min(2017, year_max))
    st.session_state.setdefault("pred_km", 45000)
    st.session_state.setdefault("pred_fuel", "Petrol" if "Petrol" in opts["fuels"] else opts["fuels"][0])
    st.session_state.setdefault("pred_trans", opts["transmissions"][0])
    st.session_state.setdefault("pred_seller", opts["seller_types"][0])
    st.session_state.setdefault("pred_owner", ordered_owners[0])

    col_form, col_result = st.columns([1.12, 1.0], gap="large")

    with col_form:
        with st.container(border=True):
            st.markdown("#### Vehicle Specifications")
            r1c1, r1c2 = st.columns(2)
            with r1c1:
                brand = st.selectbox("Brand", opts["brands"], key="pred_brand")
            available_models = brand_models.get(brand, [brand])
            if st.session_state.get("pred_model") not in available_models:
                st.session_state["pred_model"] = available_models[0]
            with r1c2:
                car_model = st.selectbox("Model", available_models, key="pred_model")

            r2c1, r2c2 = st.columns(2)
            with r2c1:
                year = st.slider(
                    "Manufacturing Year",
                    min_value=max(1992, year_min),
                    max_value=max(2026, year_max),
                    key="pred_year",
                )
            with r2c2:
                km_driven = st.number_input(
                    "Kilometers Driven",
                    min_value=100,
                    max_value=900000,
                    step=1000,
                    key="pred_km",
                )

            r3c1, r3c2 = st.columns(2)
            with r3c1:
                fuel = st.selectbox("Fuel Type", opts["fuels"], key="pred_fuel")
            with r3c2:
                transmission = st.selectbox("Transmission", opts["transmissions"], key="pred_trans")

            r4c1, r4c2 = st.columns(2)
            with r4c1:
                seller_type = st.selectbox("Seller Type", opts["seller_types"], key="pred_seller")
            with r4c2:
                owner = st.selectbox("Ownership History", ordered_owners, key="pred_owner")

            selected_model = st.selectbox(
                "Primary Valuation Model",
                model_names,
                index=model_names.index(best_model) if best_model in model_names else 0,
            )

            predict_clicked = st.button("✨ Estimate Resale Value", type="primary", width="stretch")

    car_specs = {
        "brand": brand,
        "car_model": car_model,
        "year": year,
        "km_driven": km_driven,
        "fuel": fuel,
        "transmission": transmission,
        "seller_type": seller_type,
        "owner": owner,
    }

    if predict_clicked or True:
        result = predict_single(car_specs, primary_model=selected_model)

    with col_result:
        st.markdown(
            f"""
            <div class="pred-card">
                <div class="pred-title">Estimated Value • {result['model']}</div>
                <div class="pred-price">{format_lakhs(result['predicted_price'])}</div>
                <div class="pred-exact">{format_inr(result['predicted_price'])}</div>
                <div class="pred-meta-row">
                    <span class="pred-pill">Fair Range: <b>{format_lakhs(result['range_low'])} – {format_lakhs(result['range_high'])}</b></span>
                    <span class="pred-pill">Ensemble Median: <b>{format_lakhs(result['ensemble_median'])}</b></span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ef = result["engineered_features"]
        st.markdown(
            f"""
            <div class="chip-row">
                <span class="info-chip">Car Age: {ef['car_age']:.0f} yrs</span>
                <span class="info-chip">Usage: {ef['km_per_year']:,.0f} km/yr</span>
                <span class="info-chip">log(KM): {ef['log_km_driven']:.2f}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.plotly_chart(
                make_plotly_price_gauge(result["predicted_price"], result["range_low"], result["range_high"]),
                width="stretch",
            )

    with st.container(border=True):
        st.plotly_chart(
            make_plotly_prediction_comparison(result["all_predictions"], selected_model),
            width="stretch",
        )


def page_eda(df: pd.DataFrame) -> None:
    st.markdown("## 📊 Exploratory Data Analysis")
    st.caption("Filter the dataset dynamically and explore market patterns with Plotly, Seaborn, and Matplotlib.")

    with st.expander("🔍 Filter Dataset", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        all_brands = sorted(df["brand"].unique().tolist())
        with f1:
            sel_brands = st.multiselect("Brands (empty = all)", all_brands, default=[])
        with f2:
            sel_fuels = st.multiselect("Fuel Type", sorted(df["fuel"].unique().tolist()), default=sorted(df["fuel"].unique().tolist()))
        with f3:
            sel_trans = st.multiselect("Transmission", sorted(df["transmission"].unique().tolist()), default=sorted(df["transmission"].unique().tolist()))
        with f4:
            yr_min, yr_max = int(df["year"].min()), int(df["year"].max())
            sel_years = st.slider("Year Range", yr_min, yr_max, (yr_min, yr_max))

    filtered = df[
        df["fuel"].isin(sel_fuels)
        & df["transmission"].isin(sel_trans)
        & df["year"].between(sel_years[0], sel_years[1])
    ]
    if sel_brands:
        filtered = filtered[filtered["brand"].isin(sel_brands)]

    st.caption(f"Showing **{len(filtered):,}** of **{len(df):,}** unique listings.")
    if filtered.empty:
        st.warning("No cars match the selected filters.")
        return

    tab_interactive, tab_statistical = st.tabs(["✨ Interactive Charts (Plotly)", "📈 Statistical Plots (Seaborn & Matplotlib)"])

    with tab_interactive:
        sample = filtered.sample(min(len(filtered), 2000), random_state=42)
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.plotly_chart(make_plotly_price_vs_year(sample), width="stretch")
        with c2:
            with st.container(border=True):
                st.plotly_chart(make_plotly_price_vs_km(sample), width="stretch")
        with st.container(border=True):
            st.plotly_chart(make_plotly_brand_boxplot(filtered, top_n=12), width="stretch")

    with tab_statistical:
        for title, filename in [
            ("Price Distribution & Log Transform (Seaborn)", "price_distribution.png"),
            ("Feature Correlation Heatmap (Seaborn)", "correlation_heatmap.png"),
            ("Selling Price by Categorical Features (Seaborn)", "price_by_categories.png"),
        ]:
            img_path = FIGURES_DIR / filename
            if img_path.exists():
                section_heading(title)
                with st.container(border=True):
                    st.image(str(img_path), width="stretch")


def page_models(artifacts: dict) -> None:
    meta = artifacts["metrics"]
    history = artifacts["history"]
    test_preds = artifacts["test_predictions"]

    st.markdown("## 🧠 Models & Deep Learning")
    st.caption("Head-to-head benchmark of 5 Scikit-learn regressors against the TensorFlow / Keras Deep Neural Network.")

    metrics_df = pd.DataFrame(meta["models"]).sort_values("r2", ascending=False).reset_index(drop=True)
    best = metrics_df.iloc[0]
    keras_row = metrics_df[metrics_df["model"].str.contains("Keras")].iloc[0]
    k_arch = meta["keras_architecture"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Top ML Model", best["model"], f"R² = {best['r2']:.4f}")
    with c2:
        render_kpi("Lowest MAE", format_lakhs(best["mae"]), f"RMSE: {format_lakhs(best['rmse'])}")
    with c3:
        render_kpi("Keras NN Test R²", f"{keras_row['r2']:.4f}", f"MAE: {format_lakhs(keras_row['mae'])}")
    with c4:
        render_kpi("Keras NN Params", f"{k_arch['total_params']:,}", f"EarlyStopped @ epoch {k_arch['epochs_run']}")

    section_heading("Performance Leaderboard")
    table = metrics_df[["model", "family", "r2", "cv_r2_log", "mae", "rmse", "mape"]].copy()
    table["r2"] = table["r2"].map(lambda v: f"{v:.4f}")
    table["cv_r2_log"] = table["cv_r2_log"].map(lambda v: f"{v:.4f}" if pd.notna(v) else "Val split")
    table["mae"] = table["mae"].map(format_inr)
    table["rmse"] = table["rmse"].map(format_inr)
    table["mape"] = table["mape"].map(lambda v: f"{v:.2f}%")
    table.columns = ["Model", "Framework", "Test R²", "5-Fold CV R² (log)", "MAE", "RMSE", "MAPE"]
    st.dataframe(table, width="stretch", hide_index=True)

    with st.container(border=True):
        st.plotly_chart(make_plotly_model_comparison(metrics_df), width="stretch")

    t1, t2, t3 = st.tabs(["Diagnostic Scatter & Importance", "Keras Training Curves", "Saved Matplotlib Figures"])

    with t1:
        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                diag_model = st.selectbox("Inspect Model Predictions", [m for m in test_preds.columns if m != "actual"], index=0)
                st.plotly_chart(
                    make_plotly_actual_vs_pred(test_preds["actual"].to_numpy(), test_preds[diag_model].to_numpy(), diag_model),
                    width="stretch",
                )
        with right:
            with st.container(border=True):
                st.plotly_chart(make_plotly_feature_importance(meta["feature_importances"], top_n=15), width="stretch")

    with t2:
        section_heading("Neural Network Architecture (TensorFlow / Keras)")
        st.code(
            f"""Sequential("car_price_mlp")
  Input(shape=({meta['num_encoded_features']},))
  Dense(128, activation="relu") -> BatchNormalization -> Dropout(0.12)
  Dense(64, activation="relu")  -> BatchNormalization -> Dropout(0.08)
  Dense(32, activation="relu")
  Dense(1, activation="linear")  # predicts log1p(selling_price)

Optimizer: {k_arch['optimizer']}  |  Loss: {k_arch['loss']}
Total Parameters: {k_arch['total_params']:,}  |  Epochs Run: {k_arch['epochs_run']} (EarlyStopping)""",
            language="text",
        )
        with st.container(border=True):
            st.plotly_chart(make_plotly_keras_history(history), width="stretch")

    with t3:
        for title, filename in [
            ("Model Benchmark (Matplotlib)", "model_comparison.png"),
            ("Actual vs Predicted & Residuals (Matplotlib)", "actual_vs_predicted.png"),
            ("Keras Training Curves (Matplotlib)", "keras_training_history.png"),
        ]:
            path = FIGURES_DIR / filename
            if path.exists():
                section_heading(title)
                with st.container(border=True):
                    st.image(str(path), width="stretch")


def page_batch(meta: dict) -> None:
    st.markdown("## 📁 Batch CSV Prediction")
    st.caption("Upload a CSV of car listings to generate bulk valuations and download the scored results.")

    sample_df = pd.DataFrame(
        [
            {"name": "Maruti Swift Dzire VDI", "year": 2017, "km_driven": 42000, "fuel": "Diesel", "seller_type": "Individual", "transmission": "Manual", "owner": "First Owner"},
            {"name": "Hyundai Creta 1.6 VTVT S", "year": 2018, "km_driven": 25000, "fuel": "Petrol", "seller_type": "Dealer", "transmission": "Manual", "owner": "First Owner"},
            {"name": "Toyota Innova Crysta 2.4 VX MT", "year": 2017, "km_driven": 55000, "fuel": "Diesel", "seller_type": "Dealer", "transmission": "Manual", "owner": "First Owner"},
        ]
    )

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        uploaded = st.file_uploader("Upload Car Specifications CSV", type=["csv"])
    with c2:
        model_names = list_model_names()
        chosen_model = st.selectbox(
            "Model for Batch Scoring",
            model_names,
            index=model_names.index(meta["best_model"]) if meta["best_model"] in model_names else 0,
        )
        st.download_button(
            "⬇️ Download Sample CSV Template",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_cars_template.csv",
            mime="text/csv",
            width="stretch",
        )

    source_df = None
    if uploaded is not None:
        source_df = pd.read_csv(uploaded)
    elif st.checkbox("Try immediately with the 3-car sample template"):
        source_df = sample_df

    if source_df is not None:
        with st.spinner(f"Scoring {len(source_df):,} vehicles using {chosen_model}..."):
            scored = predict_batch(source_df, model_name=chosen_model)

        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi("Cars Scored", f"{len(scored):,}")
        with k2:
            render_kpi("Avg Predicted Price", format_lakhs(scored["predicted_price_inr"].mean()))
        with k3:
            render_kpi("Total Fleet Value", format_lakhs(scored["predicted_price_inr"].sum()))

        st.markdown("")
        st.dataframe(scored, width="stretch", hide_index=True)

        if len(scored) >= 2:
            fig = px.histogram(
                scored,
                x="predicted_price_lakhs",
                nbins=min(25, len(scored)),
                labels={"predicted_price_lakhs": "Predicted Price (₹ Lakhs)"},
                color_discrete_sequence=["#22D3EE"],
            )
            fig.update_layout(
                template="plotly_dark",
                height=340,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.58)",
                title="Distribution of Predicted Prices (₹ Lakhs)",
            )
            with st.container(border=True):
                st.plotly_chart(fig, width="stretch")

        st.download_button(
            "📥 Download Predictions CSV",
            data=scored.to_csv(index=False).encode("utf-8"),
            file_name="car_price_predictions.csv",
            mime="text/csv",
            type="primary",
        )


def main() -> None:
    if not ensure_trained():
        return

    artifacts = get_artifacts()
    meta = artifacts["metrics"]
    df = get_dataset()

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <p class="sidebar-brand-title">🚗 AutoValuate AI</p>
                <p class="sidebar-brand-sub">Car Price Prediction Studio</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            [
                "🏠 Overview & KPIs",
                "💰 Predict Car Price",
                "📊 Exploratory Analysis",
                "🧠 Models & Deep Learning",
                "📁 Batch Prediction",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown(
            f"""
            <div class="sidebar-status">
                <span class="status-dot"></span><b>Models Ready</b><br/>
                Best: <b>{meta['best_model']}</b><br/>
                Dataset: <b>{meta['cleaned_rows']:,}</b> unique cars<br/>
                Features: <b>{meta['num_encoded_features']}</b> encoded
            </div>
            """,
            unsafe_allow_html=True,
        )

    if page == "🏠 Overview & KPIs":
        page_overview(meta, df)
    elif page == "💰 Predict Car Price":
        page_predict(meta)
    elif page == "📊 Exploratory Analysis":
        page_eda(df)
    elif page == "🧠 Models & Deep Learning":
        page_models(artifacts)
    elif page == "📁 Batch Prediction":
        page_batch(meta)


if __name__ == "__main__":
    main()
