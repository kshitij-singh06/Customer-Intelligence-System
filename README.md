# Customer Intelligence System

> **Predict Customer Lifetime Value & Churn | Strategic Segmentation | Data-Driven Decisions**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io)

A production-ready machine learning system that predicts **Customer Lifetime Value (CLV)** and **Churn Probability** to enable data-driven customer retention and growth strategies. By combining regression and classification models, the system segments customers into strategic quadrants and provides actionable business recommendations.

![Dashboard Preview](assets/dashboard_preview.png)

---

## Key Features

| Feature | Description |
|---------|-------------|
| **CLV Prediction** | Forecast customer revenue with **93% R²** accuracy using LightGBM |
| **Churn Prediction** | Identify at-risk customers with **95%+ AUC** using XGBoost |
| **Strategic Segmentation** | 2×2 matrix combining CLV and churn risk into 4 actionable segments |
| **Actionable Insights** | Personalized recommendations per customer segment |
| **Interactive Dashboard** | Streamlit web application for business users |
| **Model Interpretability** | SHAP-based feature importance analysis |
| **Batch Predictions** | Upload CSV files for bulk customer scoring |

---

## Business Impact

| Metric | Value |
|--------|-------|
| **Revenue at Risk Identified** | £172K+ from At-Risk VIPs |
| **Customers Analyzed** | 4,168 unique customers |
| **Transactions Processed** | 541,909 transactions |
| **Features Engineered** | 39 behavioral features |
| **Prediction Speed** | <3 seconds for 10K customers |

---

## Model Performance

### CLV Model (LightGBM Regressor)

| Metric | Score |
|--------|-------|
| **R² (Log Scale)** | 0.99 |
| **R² (Original Scale)** | 0.93 |
| **MAE** | £123 |
| **RMSE** | £445 |

### Churn Model (XGBoost Classifier)

| Metric | Score |
|--------|-------|
| **ROC-AUC** | 0.95+ |
| **Precision** | 0.95+ |
| **Recall** | 0.95+ |
| **F1-Score** | 0.95+ |

---

## Strategic Segmentation Matrix

The system creates a 2×2 segmentation matrix based on CLV and churn risk:

```
                    LOW RISK                 HIGH RISK
                 ┌─────────────────────┬─────────────────────┐
    HIGH VALUE   │  CHAMPIONS          │  AT-RISK VIPs       │
                 │  Nurture & Retain   │  Urgent Retention   │
                 ├─────────────────────┼─────────────────────┤
    LOW VALUE    │  POTENTIAL          │  LOW PRIORITY       │
                 │  Develop & Grow     │  Maintain Efficiently│
                 └─────────────────────┴───────────────────┘
```

### Segment Actions

| Segment | Strategy | Example Actions |
|---------|----------|-----------------|
| **Champions** | Nurture & Retain | VIP program, early access, referral rewards |
| **At-Risk VIPs** | Urgent Intervention | Win-back campaigns, personal outreach, discounts |
| **Potential Growth** | Develop & Grow | Cross-sell, upsell, engagement programs |
| **Low Priority** | Maintain Efficiently | Automated touchpoints, self-service |

---

## Tech Stack

| Category | Technologies |
|----------|--------------|
| **ML/Data Science** | Python, scikit-learn, XGBoost, LightGBM, SHAP |
| **Visualization** | Matplotlib, Seaborn, Streamlit |
| **Data Processing** | Pandas, NumPy |
| **Deployment** | Streamlit |
| **Serialization** | Joblib |

---

## Project Structure

```
customer-intelligence-system/
├── app.py                          # Streamlit web application
├── train_improved_models.py        # Model training pipeline
├── generate_shap_analysis.py       # SHAP feature importance
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── LICENSE                         # MIT License
│
└── customer_intelligence_system/
    ├── models/                     # Trained model artifacts
    │   ├── clv_model.pkl
    │   ├── churn_model.pkl
    │   ├── feature_columns.pkl
    │   ├── optimal_threshold.pkl
    │   └── model_metadata.json
    │
    ├── data/
    │   ├── raw/                    # Original dataset
    │   ├── processed/              # Cleaned data
    │   └── features/               # Engineered features
    │
    └── outputs/                    # Analysis outputs
        ├── clv_feature_importance.csv
        ├── churn_feature_importance.csv
        └── shap_analysis.json
```

---

## Quick Start

### Prerequisites

- Python 3.9+
- pip package manager

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/customer-intelligence-system.git
cd customer-intelligence-system

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the application
streamlit run app.py
```

### Using the Dashboard

1. **Demo Mode**: Explore with pre-loaded sample data
2. **Upload Raw Data**: Process your own transaction data (CSV/Excel)
3. **Upload Features**: Use pre-computed customer features

---

## Feature Engineering

The system engineers **39 behavioral features** across multiple dimensions:

### RFM Features (7)
- `recency`, `frequency`, `monetary`
- `avg_order_value`, `days_as_customer`, `monetary_per_day`, `rfm_score`

### Purchase Pattern Features (9)
- `purchase_frequency`, `avg_days_between_purchases`, `std_days_between_purchases`
- `avg_items_per_order`, `avg_unique_products_per_order`
- `std_order_value`, `cv_order_value`, `spending_trend`

### Product Diversity Features (6)
- `unique_products`, `total_items_purchased`, `unique_product_ratio`
- `product_entropy`, `repeat_purchase_rate`, `avg_new_products_per_month`

### Temporal Features (5)
- `dominant_day_of_week`, `dow_concentration`, `weekend_ratio`
- `seasonality_index`, `lifecycle_stage`

### Behavioral Features (5)
- `velocity_trend`, `return_rate`, `price_variability`
- `acquisition_month`, `acquisition_year`, `days_since_acquisition`

### Interaction Features (7)
- `monetary_log`, `total_items_log`, `avg_order_value_log`
- `monetary_x_frequency`, `recency_x_frequency`
- `value_per_day`, `engagement_score`

---

## Model Interpretability

### Top CLV Drivers (SHAP Analysis)
1. **Spending Trend** (6.2%) - Customer spending trajectory
2. **Recency** (5.5%) - Days since last purchase
3. **Seasonality Index** (5.1%) - Seasonal purchasing patterns

### Top Churn Drivers
1. **Recency** (53.7%) - Primary churn indicator
2. **Recency x Frequency** (46.3%) - Engagement interaction

---

## Sample Output

```
Key Metrics
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Total Customers:      4,168
Total Predicted CLV:  £2,144,153
Average CLV:          £514
At-Risk VIPs:         342

Revenue at Risk Analysis
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Revenue at Risk:      £172,057
Recoverable (30%):    £51,617
Campaign Cost:        £17,100
Projected ROI:        202%
```

---

## Dataset

This project uses the [UCI Online Retail Dataset](https://archive.ics.uci.edu/ml/datasets/online+retail):

- **Records**: 541,909 transactions
- **Period**: December 2010 - December 2011
- **Customers**: 4,372 unique customers
- **Products**: 4,070 unique products
- **Countries**: 38 countries (primarily UK)

---

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---



