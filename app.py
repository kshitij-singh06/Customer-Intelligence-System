import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------
# Load artifacts
# -----------------------
@st.cache_resource
def load_artifacts():
    clv_model = joblib.load("models/clv_model.pkl")
    churn_model = joblib.load("models/churn_model.pkl")
    feature_cols = joblib.load("models/feature_columns.pkl")
    return clv_model, churn_model, feature_cols

clv_model, churn_model, FEATURE_COLS = load_artifacts()

# -----------------------
# Segmentation logic
# -----------------------
def segment_customers(df):
    clv_thresh = df["predicted_clv"].median()
    churn_thresh = 0.5

    conditions = [
        (df.predicted_clv >= clv_thresh) & (df.churn_probability < churn_thresh),
        (df.predicted_clv >= clv_thresh) & (df.churn_probability >= churn_thresh),
        (df.predicted_clv < clv_thresh) & (df.churn_probability < churn_thresh),
        (df.predicted_clv < clv_thresh) & (df.churn_probability >= churn_thresh)
    ]

    labels = [
        "Champions",
        "At-Risk VIPs",
        "Potential Growth",
        "Low Priority"
    ]

    
    df["segment"] = np.select(conditions, labels, default="Undefined")

    return df

# -----------------------
# App UI
# -----------------------
st.set_page_config(page_title="Customer Intelligence System", layout="wide")

st.title("🎯 Customer Intelligence System")
st.write("Predict CLV • Predict Churn • Strategic Segmentation")

uploaded_file = st.file_uploader("Upload customer feature CSV", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.success(f"Loaded {len(df)} customers")

    X = df[FEATURE_COLS]

    df["predicted_clv"] = clv_model.predict(X)
    df["churn_probability"] = churn_model.predict_proba(X)[:, 1]

    df = segment_customers(df)

    # KPIs
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers", len(df))
    c2.metric("Total Predicted CLV", f"${df.predicted_clv.sum():,.0f}")
    c3.metric("At-Risk VIPs", (df.segment == "At-Risk VIPs").sum())

    st.subheader("Segment Distribution")
    st.dataframe(df.segment.value_counts())

    st.subheader("Customer Predictions")
    st.dataframe(
        df[["CustomerID", "predicted_clv", "churn_probability", "segment"]]
        .sort_values("predicted_clv", ascending=False)
    )
