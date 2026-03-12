# AI-Powered Crop Yield Prediction System — GreenGrow Farmers Cooperative

Predicting crop yield using Linear Regression trained on FAO & World Bank agricultural data to help 250 farmers in Maharashtra reduce revenue losses and optimize resource planning.

## Business Problem Statement

GreenGrow Farmers Cooperative faces significant financial losses due to inaccurate crop yield estimation. Currently, farmers rely on traditional methods with a 20% estimation error, resulting in:

- **₹1.8 Crore** annual revenue loss across the cooperative
- **15%** produce wastage due to poor demand planning
- **12%** increase in loan repayment delays
- Supply inconsistency affecting long-term buyer contracts

This project evaluates whether a **₹40 Lakh** investment in an AI-powered prediction system is financially beneficial and technically feasible.

## Economic Concepts Applied

- **Cost-Benefit Analysis** — ROI and payback period calculation for the ₹40 Lakh investment
- **Demand-Supply Planning** — Accurate yield forecasts enable better storage, transport, and sales planning
- **Revenue Optimization** — Reduced estimation error directly translates to reduced revenue loss
- **Risk Mitigation** — Predictable income improves loan repayment and financial stability
- **Supply Chain Efficiency** — Reliable forecasts enable long-term buyer contracts

## AI Technique Used

| Technique | Library | Purpose |
|-----------|---------|---------|
| Linear Regression | scikit-learn | Predict continuous crop yield (hg/ha) from agricultural features |
| StandardScaler | scikit-learn | Feature normalization for model training |
| LabelEncoder | scikit-learn | Convert categorical features (country, crop) to numeric |
| Train-Test Split | scikit-learn | 80/20 split for model validation |

## Dataset

**Source:** [Crop Yield Prediction Dataset — Kaggle](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset) (FAO & World Bank)

**Features:** Area (country), Item (crop type), Year, Average Rainfall (mm/year), Pesticides (tonnes), Average Temperature (°C)

**Target:** Crop Yield (hg/ha)

## Project Structure

```
├── crop_yield_analysis.ipynb   → Jupyter notebook (full analysis pipeline)
├── streamlit_app.py            → Streamlit web app (dashboard + predictor)
├── yield_df.csv                → Dataset (download from Kaggle)
├── requirements.txt            → Python dependencies
└── README.md                   → This file
```

## Screenshots

### Dashboard — Yield Trends & Analysis
Interactive dashboard with KPI metrics, yearly yield trends, crop comparisons, rainfall/temperature scatter plots, and top-performing countries. All charts respond to sidebar filters.

### Yield Predictor
Users input farm conditions (country, crop, year, rainfall, pesticides, temperature) and receive a predicted yield with confidence metrics and comparison to global averages.

### Business Impact
Financial feasibility analysis showing ROI, payback period, 5-year cumulative benefit projection, and before/after comparison of key metrics.

## Deployment

**Live App:** [Streamlit Cloud Deployment](#)

### Run Locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Team

ITM Group of Institutions — Business Studies
