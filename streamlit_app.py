import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="GreenGrow — Crop Yield Prediction",
    page_icon="🌾",
    layout="wide",
)


@st.cache_data
def load_data():
    df = pd.read_csv("yield_df.csv")
    df.columns = df.columns.str.strip()
    df.drop(columns=["Unnamed: 0"], errors="ignore", inplace=True)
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
    df_model = pd.get_dummies(df, columns=["Area", "Item"], drop_first=True)

    target = "yield_hg_per_ha"
    feature_cols = [c for c in df_model.columns if c != target]

    X = df_model[feature_cols]
    y = df_model[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    mask = y_test != 0
    mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100

    metrics = {
        "r2": r2_score(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "mape": mape,
    }

    return model, scaler, feature_cols, metrics, y_test, y_pred


df = load_data()
model, scaler, feature_cols, metrics, y_test, y_pred = train_model(df.copy())

st.sidebar.title("🌾 GreenGrow AI")
st.sidebar.markdown("**Crop Yield Prediction System**")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", ["Dashboard", "Yield Predictor", "Business Impact"])
st.sidebar.markdown("---")

if page == "Dashboard":
    crops = st.sidebar.multiselect("Filter Crops", df["Item"].unique(), default=list(df["Item"].unique()))
    year_range = st.sidebar.slider("Year Range", int(df["Year"].min()), int(df["Year"].max()), (int(df["Year"].min()), int(df["Year"].max())))

if page == "Dashboard":
    st.title("🌾 Crop Yield Analysis Dashboard")
    st.markdown("Interactive analysis of global crop yield data from FAO & World Bank")
    st.markdown("---")

    filtered = df[(df["Item"].isin(crops)) & (df["Year"].between(*year_range))]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(filtered):,}")
    c2.metric("Countries", filtered["Area"].nunique())
    c3.metric("Avg Yield", f"{filtered['yield_hg_per_ha'].mean():,.0f} hg/ha")
    c4.metric("Crops", filtered["Item"].nunique())

    st.markdown("---")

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

    top = filtered.groupby("Area")["yield_hg_per_ha"].mean().sort_values(ascending=False).head(15).reset_index()
    fig = px.bar(top, x="Area", y="yield_hg_per_ha",
                 title="Top 15 Countries by Average Yield",
                 labels={"yield_hg_per_ha": "Yield (hg/ha)", "Area": ""},
                 color="yield_hg_per_ha", color_continuous_scale="Viridis")
    fig.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)


elif page == "Yield Predictor":
    st.title("🔮 Crop Yield Predictor")
    st.markdown("Enter farm conditions to predict expected crop yield using our Linear Regression model.")
    st.markdown("---")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R² Score", f"{metrics['r2']:.4f}")
    m2.metric("MAE", f"{metrics['mae']:,.0f} hg/ha")
    m3.metric("RMSE", f"{metrics['rmse']:,.0f} hg/ha")
    m4.metric("MAPE", f"{metrics['mape']:.1f}%")

    st.markdown("---")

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
        input_row = pd.DataFrame(0, index=[0], columns=feature_cols)
        input_row["Year"] = year
        input_row["avg_rainfall_mm"] = rainfall
        input_row["pesticides_tonnes"] = pesticides
        input_row["avg_temp_c"] = temp
        area_col = f"Area_{area}"
        item_col = f"Item_{item}"
        if area_col in input_row.columns:
            input_row[area_col] = 1
        if item_col in input_row.columns:
            input_row[item_col] = 1

        input_scaled = scaler.transform(input_row)
        prediction = model.predict(input_scaled)[0]
        prediction = max(prediction, 0)

        st.markdown("---")
        st.success(f"**Predicted Yield: {prediction:,.0f} hg/ha** ({prediction / 10000:.2f} tonnes/ha)")

        col_a, col_b = st.columns(2)
        with col_a:
            avg_yield = df[df["Item"] == item]["yield_hg_per_ha"].mean()
            diff = ((prediction - avg_yield) / avg_yield) * 100
            st.metric("vs Global Average", f"{prediction:,.0f} hg/ha", f"{diff:+.1f}%")
        with col_b:
            st.metric("Confidence (R²)", f"{metrics['r2'] * 100:.1f}%")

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


elif page == "Business Impact":
    st.title("💰 Business Impact Analysis")
    st.markdown("Financial feasibility of the ₹40 Lakh AI investment for GreenGrow Farmers Cooperative")
    st.markdown("---")

    st.subheader("Q1 — Annual Savings Calculation")
    st.markdown("As per the case study targets:")

    revenue_loss = 180
    wastage_loss = 180
    loan_delay_cost = 50

    savings_revenue = revenue_loss * 0.50
    savings_wastage = wastage_loss * 0.60
    savings_loan = loan_delay_cost * 0.40
    total_savings = savings_revenue + savings_wastage + savings_loan

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Revenue Loss Savings (50%)", f"₹{savings_revenue:.0f} L")
    col2.metric("Wastage Savings (60%)", f"₹{savings_wastage:.0f} L")
    col3.metric("Loan Delay Savings (40%)", f"₹{savings_loan:.0f} L")
    col4.metric("Total Annual Savings", f"₹{total_savings:.0f} L")

    st.markdown(f"""
    | Loss Category | Current Loss | Reduction | Savings |
    |---|---|---|---|
    | Revenue Loss (yield estimation) | ₹{revenue_loss} Lakhs | 50% | ₹{savings_revenue:.0f} Lakhs |
    | Produce Wastage | ₹{wastage_loss} Lakhs | 60% | ₹{savings_wastage:.0f} Lakhs |
    | Loan Repayment Delays | ₹{loan_delay_cost} Lakhs | 40% | ₹{savings_loan:.0f} Lakhs |
    | **Total** | | | **₹{total_savings:.0f} Lakhs** |
    """)

    st.markdown("---")

    st.subheader("Q2 — Net Benefit Calculation")
    investment = 40
    net_benefit = total_savings - investment
    roi = (net_benefit / investment) * 100
    payback_months = (investment / total_savings) * 12

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Investment", f"₹{investment} Lakhs")
    k2.metric("Net Benefit (Year 1)", f"₹{net_benefit:.0f} Lakhs")
    k3.metric("ROI (Year 1)", f"{roi:.0f}%")
    k4.metric("Payback Period", f"{payback_months:.1f} months")

    st.markdown(f"**Net Benefit = Total Savings – Investment = ₹{total_savings:.0f}L – ₹{investment}L = ₹{net_benefit:.0f} Lakhs**")

    st.markdown("---")

    years = list(range(1, 6))
    cumulative = [total_savings * y - investment for y in years]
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

    st.markdown("---")

    st.subheader("Q5 — Impact of Inaccurate Yield Estimation on Supply Chain")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Farmers**")
        st.markdown("""
        - Revenue losses from mispriced crops
        - Overproduction leads to waste
        - Underproduction leads to missed contracts
        - Unable to plan storage & transport
        - Loan defaults due to unpredictable income
        """)
    with col2:
        st.markdown("**Buyers**")
        st.markdown("""
        - Supply inconsistency disrupts planning
        - Cannot commit to long-term contracts
        - Price volatility increases costs
        - Need to find alternative suppliers
        - Quality issues from poor storage
        """)
    with col3:
        st.markdown("**Supply Chain**")
        st.markdown("""
        - Inefficient logistics & cold storage use
        - Demand-supply mismatch across markets
        - Higher middlemen margins due to uncertainty
        - Food wastage at distribution level
        - Reduced competitiveness of cooperative
        """)

    st.markdown("---")

    st.subheader("Before vs After AI Implementation")
    comparison = pd.DataFrame({
        "Metric": ["Yield Estimation Error", "Annual Revenue Loss", "Produce Wastage", "Loan Delay Increase", "Supply Reliability"],
        "Before (Manual)": ["20%", "₹1.8 Crores", "15%", "12% increase", "Inconsistent"],
        "After (AI Prediction)": [f"{metrics['mape']:.1f}%", f"₹{(revenue_loss - savings_revenue) / 100:.2f} Crores", "6% (reduced by 60%)", "7.2% (reduced by 40%)", "Reliable Forecasts"],
    })
    st.table(comparison)

    st.markdown("---")

    st.subheader("Recommendation")
    st.success(f"""
    **The cooperative should invest in the AI-powered crop yield prediction system.**

    - The ₹40 Lakh investment generates ₹{net_benefit:.0f} Lakhs net benefit in Year 1 alone ({roi:.0f}% ROI)
    - Payback period is just {payback_months:.1f} months
    - The Linear Regression model achieves R² = {metrics['r2']:.2f}, significantly improving on the current 20% manual error
    - Beyond financials, the system enables better supply chain planning, stable buyer contracts, and improved loan management
    - The system is scalable to more crops, regions, and data sources (satellite imagery, IoT sensors)
    """)
