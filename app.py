from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATASET_PATH = Path(__file__).parent / "house_prices_dataset.csv"
NUMERIC_FEATURES = [
    "Area_SqFt",
    "Bedrooms",
    "Bathrooms",
    "Stories",
    "Garage_Spaces",
    "Year_Built",
    "Has_Pool",
    "Has_Garden",
    "Distance_CityCenter_Km",
]
CATEGORICAL_FEATURES = ["Location_Tier", "Condition"]
TARGET_COL = "Price_USD"


st.set_page_config(
    page_title="AI House Price Prediction System",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
        color: #ffffff;
        padding: 1.5rem 1.75rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        color: #dbeafe;
        font-size: 0.98rem;
    }
    .prediction-card {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border: 1px solid #6ee7b7;
        border-left: 6px solid #059669;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        color: #064e3b;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
    }
    .prediction-card .label {
        font-size: 0.88rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #047857;
    }
    .prediction-card .value {
        font-size: 2.25rem;
        font-weight: 800;
        margin: 0.2rem 0;
        color: #064e3b;
    }
    .prediction-card .sub {
        font-size: 0.92rem;
        color: #065f46;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset(path: Path) -> pd.DataFrame:
    """Load the housing dataset from CSV."""
    return pd.read_csv(path)


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing pipeline for numeric and categorical columns."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


@st.cache_resource
def train_models(df: pd.DataFrame) -> dict:
    """Train and evaluate multiple regression models on the housing dataset."""
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model_specs = {
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=220, learning_rate=0.06, max_depth=4, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=14, random_state=42, n_jobs=-1
        ),
        "Linear Regression": LinearRegression(),
    }

    trained = {}
    metrics_rows = []

    for name, estimator in model_specs.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

        trained[name] = {
            "pipeline": pipeline,
            "r2": r2,
            "mae": mae,
            "rmse": rmse,
            "y_test": y_test,
            "y_pred": preds,
        }
        metrics_rows.append(
            {
                "Model": name,
                "R2 Score": round(r2, 4),
                "MAE ($)": round(mae, 0),
                "RMSE ($)": round(rmse, 0),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values(
        by="R2 Score", ascending=False
    ).reset_index(drop=True)

    return {
        "models": trained,
        "metrics_df": metrics_df,
        "best_model_name": metrics_df.iloc[0]["Model"],
        "train_size": len(X_train),
        "test_size": len(X_test),
    }


def extract_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    """Extract readable feature importances or absolute coefficients from a pipeline."""
    pre = pipeline.named_steps["preprocessor"]
    reg = pipeline.named_steps["regressor"]
    feature_names = pre.get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "").replace("_", " ")
        for name in feature_names
    ]

    if hasattr(reg, "feature_importances_"):
        scores = reg.feature_importances_
    elif hasattr(reg, "coef_"):
        raw = np.abs(reg.coef_)
        scores = raw / raw.sum() if raw.sum() > 0 else raw
    else:
        scores = np.zeros(len(clean_names))

    imp_df = (
        pd.DataFrame({"Feature": clean_names, "Importance": scores})
        .sort_values(by="Importance", ascending=False)
        .head(10)
        .sort_values(by="Importance", ascending=True)
    )
    return imp_df


def find_comparable_properties(df: pd.DataFrame, user_input: dict, top_n: int = 5) -> pd.DataFrame:
    """Return top-N closest properties from the dataset for price benchmarking."""
    subset = df[df["Location_Tier"] == user_input["Location_Tier"]].copy()
    if len(subset) < top_n:
        subset = df.copy()

    subset["Similarity_Score"] = (
        np.abs(subset["Area_SqFt"] - user_input["Area_SqFt"]) / 500.0
        + np.abs(subset["Bedrooms"] - user_input["Bedrooms"]) * 0.8
        + np.abs(subset["Bathrooms"] - user_input["Bathrooms"]) * 0.6
        + np.abs(subset["Distance_CityCenter_Km"] - user_input["Distance_CityCenter_Km"]) / 5.0
    )
    cols = [
        "Area_SqFt",
        "Bedrooms",
        "Bathrooms",
        "Location_Tier",
        "Condition",
        "Year_Built",
        "Distance_CityCenter_Km",
        "Price_USD",
    ]
    return subset.sort_values("Similarity_Score").head(top_n)[cols]


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🏠 AI House Price Prediction System</h1>
            <p>End-to-End Machine Learning Valuation Web App &bull; Scikit-learn + Pandas + Matplotlib + Streamlit</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    render_hero()

    if not DATASET_PATH.exists():
        st.error(f"Dataset file not found at `{DATASET_PATH}`.")
        st.stop()

    df = load_dataset(DATASET_PATH)
    bundle = train_models(df)
    metrics_df = bundle["metrics_df"]
    best_model_name = bundle["best_model_name"]

    with st.sidebar:
        st.header("⚙️ Model Configuration")
        selected_model = st.selectbox(
            "Select ML Algorithm",
            options=metrics_df["Model"].tolist(),
            index=0,
            help="Models are ranked by test-set R² score.",
        )
        active = bundle["models"][selected_model]

        st.metric("Test R² Score", f"{active['r2']:.4f}")
        st.metric("Mean Absolute Error", f"${active['mae']:,.0f}")
        st.metric("Root Mean Squared Error", f"${active['rmse']:,.0f}")

        st.divider()
        st.caption(
            f"Dataset: **{len(df):,}** properties\n\n"
            f"Train Split: **{bundle['train_size']:,}** | Test Split: **{bundle['test_size']:,}**\n\n"
            f"Best Model: **{best_model_name}**"
        )

    tab_predict, tab_performance, tab_explorer = st.tabs(
        ["💰 Price Predictor", "📊 Model Performance", "🗂️ Dataset Explorer"]
    )

    with tab_predict:
        col_form, col_result = st.columns([1.15, 1.0], gap="large")

        with col_form:
            st.subheader("Enter Property Specifications")
            c1, c2 = st.columns(2)
            with c1:
                area_sqft = st.slider("Living Area (Sq Ft)", 550, 6000, 2300, step=50)
                bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
                bathrooms = st.select_slider(
                    "Bathrooms",
                    options=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
                    value=2.0,
                )
                stories = st.selectbox("Stories", [1, 2, 3], index=1)
                garage_spaces = st.selectbox("Garage Spaces", [0, 1, 2, 3], index=2)

            with c2:
                year_built = st.slider("Year Built", 1965, 2024, 2008)
                location_tier = st.selectbox(
                    "Location Tier",
                    options=["Downtown", "Midtown", "Suburban", "Waterfront", "Rural"],
                    index=2,
                )
                condition = st.selectbox(
                    "Property Condition",
                    options=["Fair", "Good", "Very Good", "Excellent"],
                    index=2,
                )
                distance_km = st.slider(
                    "Distance to City Center (km)", 0.5, 45.0, 9.5, step=0.5
                )
                has_pool = st.checkbox("Swimming Pool", value=False)
                has_garden = st.checkbox("Private Garden", value=True)

        user_input = {
            "Area_SqFt": area_sqft,
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms,
            "Stories": stories,
            "Garage_Spaces": garage_spaces,
            "Year_Built": year_built,
            "Location_Tier": location_tier,
            "Condition": condition,
            "Has_Pool": int(has_pool),
            "Has_Garden": int(has_garden),
            "Distance_CityCenter_Km": distance_km,
        }
        input_df = pd.DataFrame([user_input])
        predicted_price = float(active["pipeline"].predict(input_df)[0])
        low_est = max(50000.0, predicted_price - active["mae"])
        high_est = predicted_price + active["mae"]
        price_per_sqft = predicted_price / area_sqft
        tier_avg = df.loc[df["Location_Tier"] == location_tier, TARGET_COL].mean()
        delta_pct = ((predicted_price - tier_avg) / tier_avg) * 100.0

        with col_result:
            st.subheader("Estimated Market Valuation")
            st.markdown(
                f"""
                <div class="prediction-card">
                    <div class="label">Predicted House Price ({selected_model})</div>
                    <div class="value">${predicted_price:,.0f}</div>
                    <div class="sub">
                        Expected Range: <strong>${low_est:,.0f} &ndash; ${high_est:,.0f}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Price / Sq Ft", f"${price_per_sqft:,.0f}")
            m2.metric(f"{location_tier} Avg", f"${tier_avg:,.0f}")
            m3.metric("Vs. Area Avg", f"{delta_pct:+.1f}%")

            st.markdown("#### Comparable Market Listings")
            comps = find_comparable_properties(df, user_input, top_n=5)
            st.dataframe(
                comps.style.format(
                    {
                        "Area_SqFt": "{:,}",
                        "Bathrooms": "{:.1f}",
                        "Distance_CityCenter_Km": "{:.1f} km",
                        "Price_USD": "${:,.0f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    with tab_performance:
        st.subheader("Model Benchmark Comparison")
        st.dataframe(
            metrics_df.style.format(
                {
                    "R2 Score": "{:.4f}",
                    "MAE ($)": "${:,.0f}",
                    "RMSE ($)": "${:,.0f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        chart_col1, chart_col2 = st.columns(2, gap="large")

        with chart_col1:
            st.markdown(f"**Actual vs. Predicted Prices ({selected_model})**")
            fig1, ax1 = plt.subplots(figsize=(6.2, 4.4))
            y_test = active["y_test"]
            y_pred = active["y_pred"]
            ax1.scatter(y_test / 1000, y_pred / 1000, alpha=0.55, color="#2563eb", edgecolors="white", linewidth=0.5)
            lims = [
                min(y_test.min(), y_pred.min()) / 1000,
                max(y_test.max(), y_pred.max()) / 1000,
            ]
            ax1.plot(lims, lims, "--", color="#dc2626", linewidth=1.8, label="Ideal Fit")
            ax1.set_xlabel("Actual Price ($ Thousands)")
            ax1.set_ylabel("Predicted Price ($ Thousands)")
            ax1.set_title(f"Test Set Accuracy (R² = {active['r2']:.4f})")
            ax1.legend()
            ax1.grid(alpha=0.25)
            fig1.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with chart_col2:
            st.markdown(f"**Top 10 Influential Features ({selected_model})**")
            imp_df = extract_feature_importance(active["pipeline"])
            fig2, ax2 = plt.subplots(figsize=(6.2, 4.4))
            ax2.barh(imp_df["Feature"], imp_df["Importance"], color="#059669")
            ax2.set_xlabel("Relative Importance")
            ax2.set_title("Key Drivers of House Price")
            ax2.grid(axis="x", alpha=0.25)
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

    with tab_explorer:
        st.subheader("Housing Dataset Overview & Exploratory Analysis")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Houses", f"{len(df):,}")
        k2.metric("Average Price", f"${df[TARGET_COL].mean():,.0f}")
        k3.metric("Median Area", f"{df['Area_SqFt'].median():,.0f} sq ft")
        k4.metric("Price Range", f"${df[TARGET_COL].min():,.0f} - ${df[TARGET_COL].max():,.0f}")

        f_col1, f_col2 = st.columns(2)
        with f_col1:
            tier_filter = st.multiselect(
                "Filter by Location Tier",
                options=sorted(df["Location_Tier"].unique().tolist()),
                default=sorted(df["Location_Tier"].unique().tolist()),
            )
        with f_col2:
            cond_filter = st.multiselect(
                "Filter by Condition",
                options=["Fair", "Good", "Very Good", "Excellent"],
                default=["Fair", "Good", "Very Good", "Excellent"],
            )

        filtered_df = df[
            df["Location_Tier"].isin(tier_filter) & df["Condition"].isin(cond_filter)
        ]

        e1, e2 = st.columns(2, gap="large")
        with e1:
            fig3, ax3 = plt.subplots(figsize=(6.2, 4.0))
            ax3.hist(filtered_df[TARGET_COL] / 1000, bins=24, color="#3b82f6", edgecolor="white")
            ax3.set_xlabel("Price ($ Thousands)")
            ax3.set_ylabel("Number of Houses")
            ax3.set_title("Distribution of House Prices")
            ax3.grid(axis="y", alpha=0.25)
            fig3.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)

        with e2:
            fig4, ax4 = plt.subplots(figsize=(6.2, 4.0))
            tier_means = (
                filtered_df.groupby("Location_Tier")[TARGET_COL]
                .mean()
                .sort_values(ascending=True)
            )
            ax4.barh(tier_means.index, tier_means.values / 1000, color="#6366f1")
            ax4.set_xlabel("Average Price ($ Thousands)")
            ax4.set_title("Average House Price by Location Tier")
            ax4.grid(axis="x", alpha=0.25)
            fig4.tight_layout()
            st.pyplot(fig4)
            plt.close(fig4)

        st.markdown(f"Showing **{len(filtered_df):,}** matching records")
        st.dataframe(filtered_df.head(100), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
