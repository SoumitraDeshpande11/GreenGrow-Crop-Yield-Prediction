import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="GreenGrow — Crop Yield Prediction",
    page_icon="🌾",
    layout="wide",
)

# --- Load & Prepare Data ---
@st.cache_data
def load_data():
    df = pd.read_csv("yield_df.csv")
    df.columns = df.columns.str.strip()
    df.dropna(inplace=True)
    df.rename(columns={
        "hg/ha_yield": "yield_hg_per_ha",
        "average_rain_fall_mm_per_year": "avg_rainfall_mm",
        "pesticides_tonnes": "pesticides_tonnes",
        "avg_temp": "avg_temp_c",
    }, inplace=True)
    return df


@st.cache_resource
def train_model(df):
    le_area = LabelEncoder()
    le_item = LabelEncoder()
    df["Area_encoded"] = le_area.fit_transform(df["Area"])
    df["Item_encoded"] = le_item.fit_transform(df["Item"])

    features = ["Area_encoded", "Item_encoded", "Year", "avg_rainfall_mm", "pesticides_tonnes", "avg_temp_c"]
    X = df[features]
    y = df["yield_hg_per_ha"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    metrics = {
        "r2": r2_score(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "mape": np.mean(np.abs((y_test - y_pred) / y_test)) * 100,
    }

    return model, scaler, le_area, le_item, features, metrics, y_test, y_pred


df = load_data()
model, scaler, le_area, le_item, features, metrics, y_test, y_pred = train_model(df.copy())

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("🌾 GreenGrow AI")
st.sidebar.markdown("**Crop Yield Prediction System**")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", ["Dashboard", "Yield Predictor", "Business Impact"])
st.sidebar.markdown("---")

# Sidebar filters (for dashboard)
if page == "Dashboard":
    crops = st.sidebar.multiselect("Filter Crops", df["Item"].unique(), default=list(df["Item"].unique()))
    year_range = st.sidebar.slider("Year Range", int(df["Year"].min()), int(df["Year"].max()), (int(df["Year"].min()), int(df["Year"].max())))

# ============================================================
# PAGE 1 — DASHBOARD
# ============================================================
if page == "Dashboard":
    st.title("🌾 Crop Yield Analysis Dashboard")
    st.markdown("Interactive analysis of global crop yield data from FAO & World Bank")
    st.markdown("---")

    filtered = df[(df["Item"].isin(crops)) & (df["Year"].between(*year_range))]

    # KPI Row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(filtered):,}")
    c2.metric("Countries", filtered["Area"].nunique())
    c3.metric("Avg Yield", f"{filtered['yield_hg_per_ha'].mean():,.0f} hg/ha")
    c4.metric("Crops", filtered["Item"].nunique())

    st.markdown("---")

    # Row 1 — Yield trend + Crop comparison
    col1, col2 = st.columns(2)

    with col1:
        yearly = filtered.groupby("Year")["yield_hg_per_ha"].mean().reset_index()
        fig = px.line(yearly, x="Year", y="yield_hg_per_ha",
                      title="Average Yield Trend Over Years",
                      labels={"yield_hg_per_ha": "Yield (hg/ha)"})
        fig.update_traces(line_color="#2ecc71", line_width=3)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        crop_avg = filtered.groupby("Item")["yield_hg_per_ha"].mean().sort_values(ascending=True).reset_index()
        fig = px.bar(crop_avg, x="yield_hg_per_ha", y="Item", orientation="h",
                     title="Average Yield by Crop",
                     labels={"yield_hg_per_ha": "Yield (hg/ha)", "Item": ""},
                     color="yield_hg_per_ha", color_continuous_scale="Viridis")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Row 2 — Scatter plots
    col3, col4 = st.columns(2)

    with col3:
        fig = px.scatter(filtered.sample(min(2000, len(filtered)), random_state=42),
                         x="avg_rainfall_mm", y="yield_hg_per_ha", color="Item",
                         title="Yield vs Rainfall",
                         labels={"avg_rainfall_mm": "Rainfall (mm/year)", "yield_hg_per_ha": "Yield (hg/ha)"},
                         opacity=0.5)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        fig = px.scatter(filtered.sample(min(2000, len(filtered)), random_state=42),
                         x="avg_temp_c", y="yield_hg_per_ha", color="Item",
                         title="Yield vs Temperature",
                         labels={"avg_temp_c": "Avg Temperature (°C)", "yield_hg_per_ha": "Yield (hg/ha)"},
                         opacity=0.5)
        st.plotly_chart(fig, use_container_width=True)

    # Row 3 — Top countries
    top = filtered.groupby("Area")["yield_hg_per_ha"].mean().sort_values(ascending=False).head(15).reset_index()
    fig = px.bar(top, x="Area", y="yield_hg_per_ha",
                 title="Top 15 Countries by Average Yield",
                 labels={"yield_hg_per_ha": "Yield (hg/ha)", "Area": ""},
                 color="yield_hg_per_ha", color_continuous_scale="Viridis")
    fig.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE 2 — YIELD PREDICTOR
# ============================================================
elif page == "Yield Predictor":
    st.title("🔮 Crop Yield Predictor")
    st.markdown("Enter farm conditions to predict expected crop yield using our Linear Regression model.")
    st.markdown("---")

    # Model metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R² Score", f"{metrics['r2']:.4f}")
    m2.metric("MAE", f"{metrics['mae']:,.0f} hg/ha")
    m3.metric("RMSE", f"{metrics['rmse']:,.0f} hg/ha")
    m4.metric("MAPE", f"{metrics['mape']:.1f}%")

    st.markdown("---")

    # Prediction form
    col1, col2 = st.columns(2)

    with col1:
        area = st.selectbox("Country / Region", sorted(df["Area"].unique()))
        item = st.selectbox("Crop Type", sorted(df["Item"].unique()))
        year = st.slider("Year", int(df["Year"].min()), 2030, 2024)

    with col2:
        rainfall = st.number_input("Average Rainfall (mm/year)", min_value=0.0, max_value=5000.0, value=1000.0, step=50.0)
        pesticides = st.number_input("Pesticides Used (tonnes)", min_value=0.0, max_value=500000.0, value=10000.0, step=500.0)
        temp = st.number_input("Average Temperature (°C)", min_value=-10.0, max_value=50.0, value=25.0, step=0.5)

    if st.button("🌾 Predict Yield", use_container_width=True):
        area_enc = le_area.transform([area])[0] if area in le_area.classes_ else 0
        item_enc = le_item.transform([item])[0] if item in le_item.classes_ else 0

        input_data = np.array([[area_enc, item_enc, year, rainfall, pesticides, temp]])
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]

        st.markdown("---")
        st.success(f"**Predicted Yield: {prediction:,.0f} hg/ha** ({prediction/10000:.2f} tonnes/ha)")

        col_a, col_b = st.columns(2)
        with col_a:
            avg_yield = df[df["Item"] == item]["yield_hg_per_ha"].mean()
            diff = ((prediction - avg_yield) / avg_yield) * 100
            st.metric("vs Global Average", f"{prediction:,.0f} hg/ha", f"{diff:+.1f}%")
        with col_b:
            st.metric("Confidence (R²)", f"{metrics['r2']*100:.1f}%")

    # Predicted vs Actual chart
    st.markdown("---")
    st.subheader("Model Performance — Predicted vs Actual")
    sample_idx = np.random.RandomState(42).choice(len(y_test), min(500, len(y_test)), replace=False)
    perf_df = pd.DataFrame({"Actual": y_test.values[sample_idx], "Predicted": y_pred[sample_idx]})
    fig = px.scatter(perf_df, x="Actual", y="Predicted", opacity=0.4,
                     title="Predicted vs Actual Yield (Test Set)",
                     labels={"Actual": "Actual Yield (hg/ha)", "Predicted": "Predicted Yield (hg/ha)"})
    max_val = max(perf_df["Actual"].max(), perf_df["Predicted"].max())
    fig.add_trace(go.Scatter(x=[0, max_val], y=[0, max_val], mode="lines",
                             name="Perfect Prediction", line=dict(color="red", dash="dash")))
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE 3 — BUSINESS IMPACT
# ============================================================
elif page == "Business Impact":
    st.title("💰 Business Impact Analysis")
    st.markdown("Financial feasibility of the ₹40 Lakh AI investment for GreenGrow Farmers Cooperative")
    st.markdown("---")

    investment = 40  # Lakhs
    annual_loss = 180  # Lakhs
    current_error = 20
    model_error = metrics["mape"]
    error_reduction = (current_error - model_error) / current_error
    estimated_savings = annual_loss * max(error_reduction, 0)
    roi = ((estimated_savings - investment) / investment) * 100 if estimated_savings > 0 else 0
    payback_months = (investment / estimated_savings) * 12 if estimated_savings > 0 else float("inf")

    # KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Investment", "₹40 Lakhs")
    k2.metric("Annual Savings", f"₹{estimated_savings:.0f} Lakhs")
    k3.metric("ROI (Year 1)", f"{roi:.0f}%")
    k4.metric("Payback Period", f"{payback_months:.0f} months")

    st.markdown("---")

    # Problem → Solution mapping
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Current Problems")
        st.markdown("""
        - **20%** yield estimation error
        - **₹1.8 Crore** annual revenue loss
        - **15%** produce wastage
        - **12%** increase in loan repayment delays
        - Supply inconsistency hurting buyer contracts
        """)
    with col2:
        st.subheader("AI Solution Impact")
        st.markdown(f"""
        - **{model_error:.1f}%** prediction error (down from 20%)
        - **₹{estimated_savings:.0f} Lakhs** estimated annual savings
        - Better demand planning reduces wastage
        - Predictable income improves loan management
        - Reliable forecasts enable long-term contracts
        """)

    st.markdown("---")

    # 5-Year projection chart
    years = list(range(1, 6))
    cumulative = [estimated_savings * y - investment for y in years]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[f"Year {y}" for y in years],
        y=cumulative,
        marker_color=["#e74c3c" if c < 0 else "#2ecc71" for c in cumulative],
        text=[f"₹{c:.0f}L" for c in cumulative],
        textposition="outside"
    ))
    fig.update_layout(title="5-Year Cumulative Net Benefit (₹ Lakhs)",
                      yaxis_title="Net Benefit (₹ Lakhs)", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    # Comparison table
    st.subheader("Before vs After AI Implementation")
    comparison = pd.DataFrame({
        "Metric": ["Yield Estimation Error", "Annual Revenue Loss", "Produce Wastage", "Loan Delay Increase", "Supply Reliability"],
        "Before (Manual)": ["20%", "₹1.8 Crores", "15%", "12% increase", "Inconsistent"],
        "After (AI Prediction)": [f"{model_error:.1f}%", f"₹{(annual_loss - estimated_savings)/100:.2f} Crores", "Significantly Reduced", "Improved", "Reliable Forecasts"],
    })
    st.table(comparison)
