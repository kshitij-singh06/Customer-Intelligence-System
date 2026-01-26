"""
SHAP Analysis for Customer Intelligence System
Generates and saves SHAP values for model interpretability
"""

import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import json
import os

# Paths
BASE_DIR = "./customer_intelligence_system"
MODELS_DIR = f"{BASE_DIR}/models"
FEATURES_DIR = f"{BASE_DIR}/data/features"
OUTPUTS_DIR = f"{BASE_DIR}/outputs"

# Create outputs directory if needed
os.makedirs(OUTPUTS_DIR, exist_ok=True)

print("Loading models and data...")

# Load models
clv_model = joblib.load(f"{MODELS_DIR}/clv_model.pkl")
churn_model = joblib.load(f"{MODELS_DIR}/churn_model.pkl")
feature_cols = joblib.load(f"{MODELS_DIR}/feature_columns.pkl")

# Load feature data
df = pd.read_csv(f"{FEATURES_DIR}/customer_features_complete.csv")
X = df[feature_cols].copy()

print(f"Data shape: {X.shape}")
print(f"Features: {len(feature_cols)}")

# ====================================
# CLV Model SHAP Analysis
# ====================================
print("\n" + "="*50)
print("CLV Model SHAP Analysis")
print("="*50)

# Create SHAP explainer for LightGBM
clv_explainer = shap.TreeExplainer(clv_model)
clv_shap_values = clv_explainer.shap_values(X)

# Calculate mean absolute SHAP values for feature importance
clv_feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': np.abs(clv_shap_values).mean(axis=0)
}).sort_values('importance', ascending=False)

clv_feature_importance['importance_pct'] = (
    clv_feature_importance['importance'] / clv_feature_importance['importance'].sum() * 100
)

print("\nTop 10 CLV Features (by SHAP importance):")
print(clv_feature_importance.head(10).to_string(index=False))

# Save CLV SHAP summary plot
plt.figure(figsize=(10, 8))
shap.summary_plot(clv_shap_values, X, feature_names=feature_cols, show=False)
plt.title("CLV Model - SHAP Feature Importance", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUTPUTS_DIR}/clv_shap_summary.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"\n✓ Saved: {OUTPUTS_DIR}/clv_shap_summary.png")

# Save CLV SHAP bar plot
plt.figure(figsize=(10, 8))
shap.summary_plot(clv_shap_values, X, feature_names=feature_cols, plot_type="bar", show=False)
plt.title("CLV Model - Mean |SHAP| Value", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUTPUTS_DIR}/clv_shap_bar.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"✓ Saved: {OUTPUTS_DIR}/clv_shap_bar.png")

# ====================================
# Churn Model SHAP Analysis
# ====================================
print("\n" + "="*50)
print("Churn Model SHAP Analysis")
print("="*50)

# Create SHAP explainer for XGBoost
churn_explainer = shap.TreeExplainer(churn_model)
churn_shap_values = churn_explainer.shap_values(X)

# Calculate mean absolute SHAP values for feature importance
churn_feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': np.abs(churn_shap_values).mean(axis=0)
}).sort_values('importance', ascending=False)

churn_feature_importance['importance_pct'] = (
    churn_feature_importance['importance'] / churn_feature_importance['importance'].sum() * 100
)

print("\nTop 10 Churn Features (by SHAP importance):")
print(churn_feature_importance.head(10).to_string(index=False))

# Save Churn SHAP summary plot
plt.figure(figsize=(10, 8))
shap.summary_plot(churn_shap_values, X, feature_names=feature_cols, show=False)
plt.title("Churn Model - SHAP Feature Importance", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUTPUTS_DIR}/churn_shap_summary.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"\n✓ Saved: {OUTPUTS_DIR}/churn_shap_summary.png")

# Save Churn SHAP bar plot
plt.figure(figsize=(10, 8))
shap.summary_plot(churn_shap_values, X, feature_names=feature_cols, plot_type="bar", show=False)
plt.title("Churn Model - Mean |SHAP| Value", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUTPUTS_DIR}/churn_shap_bar.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"✓ Saved: {OUTPUTS_DIR}/churn_shap_bar.png")

# ====================================
# Save SHAP importance data as JSON
# ====================================
shap_analysis = {
    "clv_model": {
        "top_features": clv_feature_importance.head(10).to_dict('records'),
        "key_insight": f"'{clv_feature_importance.iloc[0]['feature']}' has the highest impact on CLV predictions ({clv_feature_importance.iloc[0]['importance_pct']:.1f}%)"
    },
    "churn_model": {
        "top_features": churn_feature_importance.head(10).to_dict('records'),
        "key_insight": f"'{churn_feature_importance.iloc[0]['feature']}' has the highest impact on churn predictions ({churn_feature_importance.iloc[0]['importance_pct']:.1f}%)"
    }
}

# Save feature importance DataFrames
clv_feature_importance.to_csv(f"{OUTPUTS_DIR}/clv_feature_importance.csv", index=False)
churn_feature_importance.to_csv(f"{OUTPUTS_DIR}/churn_feature_importance.csv", index=False)

with open(f"{OUTPUTS_DIR}/shap_analysis.json", 'w') as f:
    json.dump(shap_analysis, f, indent=2)

print(f"\n✓ Saved: {OUTPUTS_DIR}/shap_analysis.json")
print(f"✓ Saved: {OUTPUTS_DIR}/clv_feature_importance.csv")
print(f"✓ Saved: {OUTPUTS_DIR}/churn_feature_importance.csv")

# ====================================
# Print Key Insights
# ====================================
print("\n" + "="*50)
print("KEY INSIGHTS FOR RESUME")
print("="*50)

# CLV top feature
clv_top = clv_feature_importance.iloc[0]
print(f"\n📈 CLV Model:")
print(f"   Top driver: '{clv_top['feature']}' ({clv_top['importance_pct']:.1f}% impact)")

# Find monetary-related features for CLV
monetary_features = clv_feature_importance[
    clv_feature_importance['feature'].str.contains('monetary|money|value|spend', case=False)
]
if len(monetary_features) > 0:
    monetary_impact = monetary_features['importance_pct'].sum()
    print(f"   Monetary-related features: {monetary_impact:.1f}% combined impact")

# Churn top feature
churn_top = churn_feature_importance.iloc[0]
print(f"\n📉 Churn Model:")
print(f"   Top driver: '{churn_top['feature']}' ({churn_top['importance_pct']:.1f}% impact)")

# Find recency for churn
recency_row = churn_feature_importance[churn_feature_importance['feature'] == 'recency']
if len(recency_row) > 0:
    recency_impact = recency_row.iloc[0]['importance_pct']
    print(f"   Recency impact on churn: {recency_impact:.1f}%")

print("\n" + "="*50)
print("SHAP Analysis Complete!")
print("="*50)
