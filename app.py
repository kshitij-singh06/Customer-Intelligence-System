import streamlit as st
import pandas as pd
import numpy as np
import joblib
<<<<<<< HEAD
import os

# -----------------------
# Load artifacts from local models directory
# -----------------------
@st.cache_resource
def load_artifacts():
    models_dir = "./customer_intelligence_system/models"
    if not os.path.exists(f"{models_dir}/clv_model.pkl"):
        st.error(f"Models not found in {models_dir}. Please run the training cells first.")
        st.stop()
    
    clv_model = joblib.load(f"{models_dir}/clv_model.pkl")
    churn_model = joblib.load(f"{models_dir}/churn_model.pkl")
    feature_cols = joblib.load(f"{models_dir}/feature_columns.pkl")
    optimal_threshold = joblib.load(f"{models_dir}/optimal_threshold.pkl")
    return clv_model, churn_model, feature_cols, optimal_threshold

try:
    clv_model, churn_model, FEATURE_COLS, CHURN_THRESHOLD = load_artifacts()
except FileNotFoundError as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# -----------------------
# Feature Engineering Functions
# -----------------------
def clean_raw_data(df):
    """Clean raw transaction data"""
    df_clean = df.copy()
    
    # Ensure required columns exist
    required_cols = ['InvoiceNo', 'StockCode', 'Quantity', 'InvoiceDate', 'UnitPrice', 'CustomerID']
    missing_cols = [col for col in required_cols if col not in df_clean.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Remove rows without CustomerID
    df_clean = df_clean.dropna(subset=['CustomerID'])
    
    # Convert CustomerID to int
    df_clean['CustomerID'] = df_clean['CustomerID'].astype(int)
    
    # Parse dates
    df_clean['InvoiceDate'] = pd.to_datetime(df_clean['InvoiceDate'])
    
    # Remove cancelled/invalid orders
    df_clean = df_clean[df_clean['Quantity'] > 0]
    df_clean = df_clean[df_clean['UnitPrice'] > 0]
    
    # Remove non-product codes
    non_product_codes = ['POST', 'D', 'C', 'M', 'BANK', 'CRUK']
    pattern = '|'.join(non_product_codes)
    df_clean = df_clean[~df_clean['StockCode'].astype(str).str.contains(pattern, na=False)]
    
    # Calculate TotalAmount
    df_clean['TotalAmount'] = df_clean['Quantity'] * df_clean['UnitPrice']
    
    # Remove customers with < 3 transactions
    customer_txn_counts = df_clean.groupby('CustomerID').size()
    valid_customers = customer_txn_counts[customer_txn_counts >= 3].index
    df_clean = df_clean[df_clean['CustomerID'].isin(valid_customers)]
    
    return df_clean


def engineer_features(df_clean, analysis_date=None):
    """Engineer all 32 features from clean transaction data"""
    
    if analysis_date is None:
        analysis_date = df_clean['InvoiceDate'].max()
    
    customer_grp = df_clean.groupby('CustomerID')
    
    # Initialize feature DataFrame
    all_customers = pd.DataFrame(index=df_clean['CustomerID'].unique())
    all_customers.index.name = 'CustomerID'
    
    # ====================================
    # 1. RFM FEATURES
    # ====================================
    # Recency
    recency = (analysis_date - customer_grp['InvoiceDate'].max()).dt.days
    all_customers['recency'] = recency
    
    # Frequency
    all_customers['frequency'] = customer_grp['InvoiceNo'].nunique()
    
    # Monetary
    all_customers['monetary'] = customer_grp['TotalAmount'].sum()
    
    # Derived RFM
    all_customers['avg_order_value'] = all_customers['monetary'] / all_customers['frequency']
    
    # Customer lifespan
    first_purchase = customer_grp['InvoiceDate'].min()
    last_purchase = customer_grp['InvoiceDate'].max()
    all_customers['days_as_customer'] = (last_purchase - first_purchase).dt.days + 1
    
    # Monetary per day
    all_customers['monetary_per_day'] = all_customers['monetary'] / all_customers['days_as_customer']
    
    # RFM Score (quintile-based)
    all_customers['r_score'] = pd.qcut(all_customers['recency'], 5, labels=[5,4,3,2,1], duplicates='drop')
    all_customers['f_score'] = pd.qcut(all_customers['frequency'].rank(method='first'), 5, labels=[1,2,3,4,5], duplicates='drop')
    all_customers['m_score'] = pd.qcut(all_customers['monetary'], 5, labels=[1,2,3,4,5], duplicates='drop')
    
    all_customers['rfm_score'] = (
        all_customers['r_score'].astype(int) * 100 +
        all_customers['f_score'].astype(int) * 10 +
        all_customers['m_score'].astype(int)
    )
    all_customers = all_customers.drop(['r_score', 'f_score', 'm_score'], axis=1)
    
    # ====================================
    # 2. PURCHASE PATTERN FEATURES
    # ====================================
    # Purchase frequency (orders per month)
    all_customers['purchase_frequency'] = all_customers['frequency'] / (all_customers['days_as_customer'] / 30)
    
    # Time between purchases
    avg_gaps = {}
    std_gaps = {}
    
    for cid, group in df_clean.groupby('CustomerID'):
        order_dates = group.groupby('InvoiceNo')['InvoiceDate'].min().sort_values()
        if len(order_dates) > 1:
            gaps = order_dates.diff().dt.days.dropna()
            avg_gaps[cid] = gaps.mean()
            std_gaps[cid] = gaps.std() if len(gaps) > 1 else 0
        else:
            avg_gaps[cid] = 0
            std_gaps[cid] = 0
    
    all_customers['avg_days_between_purchases'] = pd.Series(avg_gaps)
    all_customers['std_days_between_purchases'] = pd.Series(std_gaps)
    
    # Order characteristics
    items_per_order = df_clean.groupby(['CustomerID', 'InvoiceNo'])['Quantity'].sum()
    all_customers['avg_items_per_order'] = items_per_order.groupby('CustomerID').mean()
    
    unique_per_order = df_clean.groupby(['CustomerID', 'InvoiceNo'])['StockCode'].nunique()
    all_customers['avg_unique_products_per_order'] = unique_per_order.groupby('CustomerID').mean()
    
    # Spending variability
    order_values = df_clean.groupby(['CustomerID', 'InvoiceNo'])['TotalAmount'].sum()
    all_customers['std_order_value'] = order_values.groupby('CustomerID').std().fillna(0)
    
    all_customers['cv_order_value'] = (
        all_customers['std_order_value'] / all_customers['avg_order_value']
    ).replace([np.inf, -np.inf], 0).fillna(0)
    
    # Spending trend
    spending_trends = {}
    for cid, group in df_clean.groupby('CustomerID'):
        monthly = group.groupby(pd.Grouper(key='InvoiceDate', freq='ME'))['TotalAmount'].sum()
        if len(monthly) >= 2:
            x = np.arange(len(monthly))
            spending_trends[cid] = np.polyfit(x, monthly.values, 1)[0]
        else:
            spending_trends[cid] = 0
    all_customers['spending_trend'] = pd.Series(spending_trends)
    
    # ====================================
    # 3. PRODUCT DIVERSITY FEATURES
    # ====================================
    all_customers['unique_products'] = customer_grp['StockCode'].nunique()
    all_customers['total_items_purchased'] = customer_grp['Quantity'].sum()
    all_customers['unique_product_ratio'] = (
        all_customers['unique_products'] / all_customers['total_items_purchased']
    )
    
    # Product entropy
    product_entropies = {}
    for cid, group in df_clean.groupby('CustomerID'):
        product_counts = group.groupby('StockCode')['Quantity'].sum()
        if len(product_counts) <= 1:
            product_entropies[cid] = 0
        else:
            dist = product_counts / product_counts.sum()
            product_entropies[cid] = -np.sum(dist * np.log2(dist + 1e-9))
    all_customers['product_entropy'] = pd.Series(product_entropies)
    
    # Repeat purchase rate
    repeat_rates = {}
    for cid, group in df_clean.groupby('CustomerID'):
        purchases_per_product = group.groupby('StockCode')['InvoiceNo'].nunique()
        products_bought_once = (purchases_per_product == 1).sum()
        total_products = len(purchases_per_product)
        repeat_rates[cid] = 1 - (products_bought_once / total_products) if total_products > 0 else 0
    all_customers['repeat_purchase_rate'] = pd.Series(repeat_rates)
    
    # Avg new products per month
    new_product_rates = {}
    for cid, group in df_clean.groupby('CustomerID'):
        monthly_groups = group.groupby(pd.Grouper(key='InvoiceDate', freq='ME'))
        if len(monthly_groups) <= 1:
            new_product_rates[cid] = group['StockCode'].nunique()
        else:
            new_products_counts = []
            seen_products = set()
            for month, month_data in monthly_groups:
                month_products = set(month_data['StockCode'].unique())
                new_products = len(month_products - seen_products)
                new_products_counts.append(new_products)
                seen_products.update(month_products)
            new_product_rates[cid] = np.mean(new_products_counts) if new_products_counts else 0
    all_customers['avg_new_products_per_month'] = pd.Series(new_product_rates)
    
    # ====================================
    # 4. TEMPORAL FEATURES
    # ====================================
    dominant_dows = {}
    dow_concentrations = {}
    for cid, group in df_clean.groupby('CustomerID'):
        dow_counts = group['InvoiceDate'].dt.dayofweek.value_counts()
        dominant_dows[cid] = dow_counts.idxmax() if len(dow_counts) > 0 else 0
        dow_concentrations[cid] = dow_counts.max() / dow_counts.sum() if len(dow_counts) > 0 else 0
    
    all_customers['dominant_day_of_week'] = pd.Series(dominant_dows)
    all_customers['dow_concentration'] = pd.Series(dow_concentrations)
    
    # Weekend ratio
    df_clean['is_weekend'] = df_clean['InvoiceDate'].dt.dayofweek >= 5
    all_customers['weekend_ratio'] = df_clean.groupby('CustomerID')['is_weekend'].mean()
    
    # Seasonality index
    seasonality_indices = {}
    for cid, group in df_clean.groupby('CustomerID'):
        monthly_spending = group.groupby(group['InvoiceDate'].dt.month)['TotalAmount'].sum()
        if len(monthly_spending) <= 1:
            seasonality_indices[cid] = 0
        else:
            seasonality_indices[cid] = monthly_spending.std() / monthly_spending.mean() if monthly_spending.mean() > 0 else 0
    all_customers['seasonality_index'] = pd.Series(seasonality_indices)
    
    # ====================================
    # 5. ADDITIONAL BEHAVIORAL FEATURES
    # ====================================
    # Lifecycle stage (simplified)
    all_customers['lifecycle_stage'] = pd.qcut(
        all_customers['days_as_customer'].rank(method='first'), 
        4, labels=[1, 2, 3, 4], duplicates='drop'
    ).astype(int)
    
    # Velocity trend
    velocity_trends = {}
    for cid, group in df_clean.groupby('CustomerID'):
        monthly = group.groupby(pd.Grouper(key='InvoiceDate', freq='ME')).size()
        if len(monthly) >= 2:
            x = np.arange(len(monthly))
            velocity_trends[cid] = np.polyfit(x, monthly.values, 1)[0]
        else:
            velocity_trends[cid] = 0
    all_customers['velocity_trend'] = pd.Series(velocity_trends)
    
    # Return rate (approximated as 0 since we filtered returns)
    all_customers['return_rate'] = 0
    
    # Price variability
    price_vars = {}
    for cid, group in df_clean.groupby('CustomerID'):
        price_vars[cid] = group['UnitPrice'].std() if len(group) > 1 else 0
    all_customers['price_variability'] = pd.Series(price_vars)
    
    # Acquisition features
    all_customers['acquisition_month'] = first_purchase.dt.month
    all_customers['acquisition_year'] = first_purchase.dt.year
    all_customers['days_since_acquisition'] = (analysis_date - first_purchase).dt.days
    
    # Fill NaN values
    all_customers = all_customers.fillna(0)
    
    # Reset index
    all_customers = all_customers.reset_index()
    
    return all_customers

=======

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
>>>>>>> 7280125e493f1d43388fc483f697729f85ca0a19

# -----------------------
# Segmentation logic
# -----------------------
def segment_customers(df):
<<<<<<< HEAD
    clv_median = df["predicted_clv"].median()
    
    # Use recency as the risk indicator since churn model has low variance
    # Higher recency (more days since last purchase) = higher risk
    # If recency is available, use it; otherwise fall back to churn probability
    
    if "recency" in df.columns:
        # Use recency - higher values mean higher risk
        risk_score = df["recency"]
    else:
        # Fall back to churn probability
        risk_score = df["churn_probability"]
    
    risk_median = risk_score.median()
    
    conditions = [
        # Champions: High CLV, low risk (low recency = recent purchase)
        (df.predicted_clv >= clv_median) & (risk_score < risk_median),
        # At-Risk VIPs: High CLV, high risk (high recency = haven't purchased recently)  
        (df.predicted_clv >= clv_median) & (risk_score >= risk_median),
        # Potential Growth: Low CLV, low risk
        (df.predicted_clv < clv_median) & (risk_score < risk_median),
        # Low Priority: Low CLV, high risk
        (df.predicted_clv < clv_median) & (risk_score >= risk_median)
=======
    clv_thresh = df["predicted_clv"].median()
    churn_thresh = 0.5

    conditions = [
        (df.predicted_clv >= clv_thresh) & (df.churn_probability < churn_thresh),
        (df.predicted_clv >= clv_thresh) & (df.churn_probability >= churn_thresh),
        (df.predicted_clv < clv_thresh) & (df.churn_probability < churn_thresh),
        (df.predicted_clv < clv_thresh) & (df.churn_probability >= churn_thresh)
>>>>>>> 7280125e493f1d43388fc483f697729f85ca0a19
    ]

    labels = [
        "Champions",
        "At-Risk VIPs",
        "Potential Growth",
        "Low Priority"
    ]

<<<<<<< HEAD
    df["segment"] = np.select(conditions, labels, default="Undefined")
    return df


# -----------------------
# Load demo data
# -----------------------
@st.cache_data
def load_demo_data():
    """Load pre-computed demo data"""
    demo_path = "./customer_intelligence_system/data/features/customer_features_complete.csv"
    if os.path.exists(demo_path):
        return pd.read_csv(demo_path)
    return None


# -----------------------
# Load SHAP/Feature Importance data
# -----------------------
@st.cache_data
def load_feature_importance():
    """Load pre-computed feature importance data"""
    outputs_dir = "./customer_intelligence_system/outputs"
    clv_path = f"{outputs_dir}/clv_feature_importance.csv"
    churn_path = f"{outputs_dir}/churn_feature_importance.csv"
    
    clv_imp = None
    churn_imp = None
    
    if os.path.exists(clv_path):
        clv_imp = pd.read_csv(clv_path)
    if os.path.exists(churn_path):
        churn_imp = pd.read_csv(churn_path)
    
    return clv_imp, churn_imp



# -----------------------
# App Configuration & UI
# -----------------------
st.set_page_config(
    page_title="Customer Intelligence System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🎯 Customer Intelligence System")
st.markdown("**Predict CLV • Predict Churn • Strategic Segmentation**")

# Sidebar information
with st.sidebar:
    st.header("ℹ️ About")
    st.write("""
    This app predicts:
    - **Customer Lifetime Value (CLV)** using LightGBM
    - **Churn Probability** using XGBoost
    - **Segment customers** based on CLV and churn risk
    """)
    st.divider()
    st.write(f"**Model Features:** {len(FEATURE_COLS)}")
    st.write(f"**Churn Threshold:** {CHURN_THRESHOLD:.4f}")

# -----------------------
# Main Input Selection
# -----------------------
st.subheader("📊 Choose Your Input Method")

# Initialize session state
if 'result_df' not in st.session_state:
    st.session_state.result_df = None
if 'current_mode' not in st.session_state:
    st.session_state.current_mode = None

input_method = st.radio(
    "How would you like to get started?",
    [
        "🚀 Demo Mode - Explore with sample data",
        "📤 Upload Raw Transaction Data - I have raw sales data",
        "📊 Upload Pre-computed Features - I have engineered features"
    ],
    index=0
)

# Reset session state if mode changed
if st.session_state.current_mode != input_method:
    st.session_state.result_df = None
    st.session_state.current_mode = input_method

df = None

# -----------------------
# DEMO MODE
# -----------------------
if input_method.startswith("🚀"):
    st.info("📊 **Demo Mode**: Explore the system with our pre-loaded sample data from a UK retail dataset.")
    
    demo_df = load_demo_data()
    if demo_df is not None:
        st.success(f"✓ Demo data loaded: {len(demo_df)} customers")
        
        # Show sample of demo data
        with st.expander("👀 Preview Demo Data"):
            st.dataframe(demo_df.head(10))
        
        if st.button("🎯 Run Predictions on Demo Data", type="primary"):
            st.session_state.result_df = demo_df
        
        if st.session_state.result_df is not None:
            df = st.session_state.result_df
    else:
        st.error("Demo data not found. Please run the Jupyter notebook first to generate the features.")

# -----------------------
# RAW TRANSACTION DATA
# -----------------------
elif input_method.startswith("📤 Upload Raw"):
    st.info("""
    📤 **Upload your raw transaction data**
    
    Your CSV should have these columns:
    - `InvoiceNo` - Transaction/Order ID
    - `StockCode` - Product ID
    - `Quantity` - Quantity purchased
    - `InvoiceDate` - Date of transaction
    - `UnitPrice` - Price per unit
    - `CustomerID` - Customer identifier
    - `Description` (optional) - Product description
    - `Country` (optional) - Customer country
    """)
    
    uploaded_file = st.file_uploader("Select a CSV file with raw transaction data", type=["csv", "xlsx"], key="raw_uploader")
    
    if uploaded_file is not None:
        try:
            # Load file
            if uploaded_file.name.endswith('.xlsx'):
                raw_df = pd.read_excel(uploaded_file)
            else:
                raw_df = pd.read_csv(uploaded_file)
            
            st.success(f"✓ Loaded {len(raw_df)} transactions")
            
            # Preview
            with st.expander("👀 Preview Raw Data"):
                st.dataframe(raw_df.head(10))
            
            # Process button
            if st.button("⚙️ Process & Generate Predictions", type="primary"):
                with st.spinner("Cleaning data..."):
                    clean_df = clean_raw_data(raw_df)
                    st.success(f"✓ Data cleaned: {len(clean_df)} valid transactions, {clean_df['CustomerID'].nunique()} customers")
                
                with st.spinner("Engineering features (this may take a moment)..."):
                    processed_df = engineer_features(clean_df)
                    st.session_state.result_df = processed_df
                    st.success(f"✓ Features engineered: {len(processed_df)} customers, {len(FEATURE_COLS)} features")
                    st.rerun()
            
            # Use processed data from session state
            if st.session_state.result_df is not None:
                df = st.session_state.result_df
                    
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
            st.info("Please ensure your file has the required columns: InvoiceNo, StockCode, Quantity, InvoiceDate, UnitPrice, CustomerID")

# -----------------------
# PRE-COMPUTED FEATURES
# -----------------------
elif input_method.startswith("📊 Upload Pre"):
    st.info(f"""
    📊 **Upload pre-computed customer features**
    
    Your CSV should already contain these {len(FEATURE_COLS)} features:
    """)
    
    with st.expander("📋 View Required Features"):
        cols = st.columns(4)
        for i, feat in enumerate(FEATURE_COLS):
            cols[i % 4].write(f"• `{feat}`")
    
    uploaded_file = st.file_uploader("Select a CSV file with customer features", type="csv")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✓ Loaded {len(df)} customers")
            
            # Validate features
            missing_features = set(FEATURE_COLS) - set(df.columns)
            if missing_features:
                st.error(f"Missing features: {missing_features}")
                df = None
                
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")


# -----------------------
# PREDICTIONS & OUTPUT
# -----------------------
if df is not None:
    try:
        # Validate features again
        missing_features = set(FEATURE_COLS) - set(df.columns)
        if missing_features:
            st.error(f"Missing features: {missing_features}")
            st.stop()
        
        # Make predictions
        X = df[FEATURE_COLS].copy()
        
        # Add engineered features to match improved model
        X['monetary_log'] = np.log1p(X['monetary'])
        X['total_items_log'] = np.log1p(X['total_items_purchased'])
        X['avg_order_value_log'] = np.log1p(X['avg_order_value'])
        X['monetary_x_frequency'] = X['monetary'] * X['frequency']
        X['recency_x_frequency'] = X['recency'] * X['frequency']
        X['value_per_day'] = X['monetary'] / (X['days_as_customer'] + 1)
        X['engagement_score'] = (
            X['frequency'] * 0.3 + 
            (1 / (X['recency'] + 1)) * 1000 * 0.3 + 
            X['repeat_purchase_rate'] * 100 * 0.4
        )
        
        # Clean up inf/NaN
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(0)
        
        with st.spinner("Making predictions..."):
            # CLV model predicts on log scale, need to transform back
            clv_pred_log = clv_model.predict(X)
            df["predicted_clv"] = np.expm1(clv_pred_log)
            df["predicted_clv"] = df["predicted_clv"].clip(lower=0)  # Ensure non-negative
            
            df["churn_probability"] = churn_model.predict_proba(X)[:, 1]
            df = segment_customers(df)
        
        st.success("✓ Predictions complete!")
        
        # Display KPIs
        st.subheader("📊 Key Metrics")
        col1, col2, col3, col4 = st.columns(4)
        
        # Calculate at-risk metrics
        at_risk_customers = df[df["segment"] == "At-Risk VIPs"]
        at_risk_count = len(at_risk_customers)
        at_risk_revenue = at_risk_customers['predicted_clv'].sum() if at_risk_count > 0 else 0
        
        with col1:
            st.metric("Total Customers", len(df))
        with col2:
            st.metric("Total Predicted CLV", f"£{df['predicted_clv'].sum():,.0f}")
        with col3:
            avg_clv = df['predicted_clv'].mean()
            st.metric("Average CLV", f"£{avg_clv:,.0f}")
        with col4:
            st.metric("At-Risk VIPs", at_risk_count)
        
        # Revenue at Risk - Additional KPIs
        st.subheader("⚠️ Revenue at Risk Analysis")
        risk_col1, risk_col2, risk_col3, risk_col4 = st.columns(4)
        
        with risk_col1:
            st.metric(
                "💰 Revenue at Risk",
                f"£{at_risk_revenue:,.0f}",
                delta=f"-{at_risk_revenue/df['predicted_clv'].sum()*100:.1f}% of total" if df['predicted_clv'].sum() > 0 else "0%",
                delta_color="inverse"
            )
        
        with risk_col2:
            # Assuming 30% retention success rate with intervention
            retention_rate = 0.30
            recoverable = at_risk_revenue * retention_rate
            st.metric(
                "🎯 Recoverable (30% retention)",
                f"£{recoverable:,.0f}",
                delta=f"+{retention_rate*100:.0f}% success rate"
            )
        
        with risk_col3:
            # Assuming retention campaign costs £50 per customer
            campaign_cost_per_customer = 50
            campaign_cost = at_risk_count * campaign_cost_per_customer
            st.metric(
                "📧 Campaign Cost",
                f"£{campaign_cost:,.0f}",
                delta=f"£{campaign_cost_per_customer}/customer"
            )
        
        with risk_col4:
            # ROI calculation
            if campaign_cost > 0:
                roi = ((recoverable - campaign_cost) / campaign_cost) * 100
                st.metric(
                    "📈 Projected ROI",
                    f"{roi:.0f}%",
                    delta="from retention campaign"
                )
        
        # Segment distribution
        st.subheader("🎯 Segment Distribution")
        segment_dist = df['segment'].value_counts().to_dict()
        col1, col2, col3, col4 = st.columns(4)
        
        colors = {
            'Champions': '🟢',
            'At-Risk VIPs': '🔴',
            'Potential Growth': '🟡',
            'Low Priority': '⚫'
        }
        
        for col, (segment, count) in zip([col1, col2, col3, col4], 
                                        [('Champions', segment_dist.get('Champions', 0)),
                                         ('At-Risk VIPs', segment_dist.get('At-Risk VIPs', 0)),
                                         ('Potential Growth', segment_dist.get('Potential Growth', 0)),
                                         ('Low Priority', segment_dist.get('Low Priority', 0))]):
            with col:
                st.metric(f"{colors[segment]} {segment}", f"{count} ({count/len(df)*100:.1f}%)")
        
        # Segment details with recommendations
        st.subheader("📈 Segment Details & Recommended Actions")
        
        # Define recommendations for each segment
        segment_recommendations = {
            'Champions': {
                'color': '🟢',
                'description': 'High-value, loyal customers with low churn risk',
                'actions': [
                    '⭐ Enroll in VIP loyalty program with exclusive perks',
                    '🎁 Offer early access to new products',
                    '💎 Provide premium customer support',
                    '📣 Invite to refer-a-friend program with rewards',
                    '🎉 Send personalized thank-you messages'
                ],
                'priority': 'NURTURE & RETAIN',
                'priority_color': 'green'
            },
            'At-Risk VIPs': {
                'color': '🔴',
                'description': 'High-value customers showing signs of disengagement',
                'actions': [
                    '🚨 URGENT: Launch win-back email campaign immediately',
                    '📞 Personal outreach from account manager',
                    '💰 Offer exclusive discount (15-20% off)',
                    '🎯 Send personalized product recommendations',
                    '📋 Conduct feedback survey to understand concerns'
                ],
                'priority': 'URGENT INTERVENTION',
                'priority_color': 'red'
            },
            'Potential Growth': {
                'color': '🟡',
                'description': 'Engaged customers with room for value growth',
                'actions': [
                    '📦 Cross-sell complementary products',
                    '⬆️ Upsell premium product tiers',
                    '📧 Nurture with educational content',
                    '🏆 Gamify engagement with rewards program',
                    '💡 Share success stories and use cases'
                ],
                'priority': 'DEVELOP & GROW',
                'priority_color': 'orange'
            },
            'Low Priority': {
                'color': '⚫',
                'description': 'Low-value customers with high churn risk',
                'actions': [
                    '📊 Monitor with automated touchpoints',
                    '✉️ Add to low-cost email nurture sequence',
                    '🔄 Consider re-engagement after 90 days',
                    '📉 Minimize acquisition cost for similar profiles',
                    '🎓 Provide self-service resources'
                ],
                'priority': 'MAINTAIN EFFICIENTLY',
                'priority_color': 'gray'
            }
        }
        
        for segment in ['Champions', 'At-Risk VIPs', 'Potential Growth', 'Low Priority']:
            segment_data = df[df['segment'] == segment]
            if len(segment_data) > 0:
                rec = segment_recommendations[segment]
                with st.expander(f"**{rec['color']} {segment}** ({len(segment_data)} customers) - {rec['priority']}"):
                    
                    # Metrics row
                    met_col1, met_col2, met_col3, met_col4 = st.columns(4)
                    with met_col1:
                        st.metric("Count", len(segment_data))
                    with met_col2:
                        st.metric("Total CLV", f"£{segment_data['predicted_clv'].sum():,.0f}")
                    with met_col3:
                        st.metric("Avg CLV", f"£{segment_data['predicted_clv'].mean():,.0f}")
                    with met_col4:
                        st.metric("Avg Churn Risk", f"{segment_data['churn_probability'].mean():.1%}")
                    
                    st.markdown(f"**Description:** {rec['description']}")
                    
                    st.markdown("**🎯 Recommended Actions:**")
                    for action in rec['actions']:
                        st.markdown(f"  {action}")
        
        # Data table
        st.subheader("📋 Customer Predictions")
        display_cols = ['predicted_clv', 'churn_probability', 'segment']
        if 'CustomerID' in df.columns:
            display_cols = ['CustomerID'] + display_cols
        
        st.dataframe(
            df[display_cols]
            .sort_values('predicted_clv', ascending=False)
            .head(100),
            use_container_width=True,
            height=400
        )
        
        # Download results
        st.subheader("💾 Download Results")
        csv = df[['predicted_clv', 'churn_probability', 'segment'] + 
                ([c for c in df.columns if c not in ['predicted_clv', 'churn_probability', 'segment']])].to_csv(index=False)
        st.download_button(
            label="Download predictions as CSV",
            data=csv,
            file_name="customer_predictions.csv",
            mime="text/csv"
        )
        
        # -----------------------
        # SHAP-based Model Interpretability
        # -----------------------
        st.divider()
        st.subheader("🔍 Model Interpretability (Feature Importance)")
        
        clv_imp, churn_imp = load_feature_importance()
        
        if clv_imp is not None and churn_imp is not None:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 📈 CLV Model Drivers")
                
                # Top insight
                top_clv = clv_imp.iloc[0]
                monetary_row = clv_imp[clv_imp['feature'] == 'monetary']
                if len(monetary_row) > 0:
                    monetary_pct = monetary_row.iloc[0]['pct']
                    st.success(f"💰 **Key Insight:** `monetary` has **{monetary_pct:.1f}%** impact on CLV predictions")
                
                # Bar chart for CLV
                chart_data = clv_imp.head(10).copy()
                chart_data = chart_data.sort_values('pct', ascending=True)
                
                import matplotlib.pyplot as plt
                fig1, ax1 = plt.subplots(figsize=(8, 5))
                bars = ax1.barh(chart_data['feature'], chart_data['pct'], color='#2E86AB')
                ax1.set_xlabel('Impact (%)', fontsize=10)
                ax1.set_title('Top 10 Features Driving CLV', fontsize=12)
                ax1.bar_label(bars, fmt='%.1f%%', padding=3)
                plt.tight_layout()
                st.pyplot(fig1)
                plt.close()
            
            with col2:
                st.markdown("### 📉 Churn Model Drivers")
                
                # Top insight
                recency_row = churn_imp[churn_imp['feature'] == 'recency']
                if len(recency_row) > 0:
                    recency_pct = recency_row.iloc[0]['pct']
                    st.warning(f"⏰ **Key Insight:** `recency` has **{recency_pct:.1f}%** impact on churn predictions")
                
                # Bar chart for Churn
                chart_data = churn_imp.head(10).copy()
                chart_data = chart_data.sort_values('pct', ascending=True)
                
                fig2, ax2 = plt.subplots(figsize=(8, 5))
                bars = ax2.barh(chart_data['feature'], chart_data['pct'], color='#E94F37')
                ax2.set_xlabel('Impact (%)', fontsize=10)
                ax2.set_title('Top 10 Features Driving Churn', fontsize=12)
                ax2.bar_label(bars, fmt='%.1f%%', padding=3)
                plt.tight_layout()
                st.pyplot(fig2)
                plt.close()
            
            # Key takeaways
            st.markdown("### 💡 Business Insights")
            
            insights_col1, insights_col2 = st.columns(2)
            
            with insights_col1:
                st.info("""
                **CLV Drivers:**
                - 💰 **Monetary value** is the strongest predictor of future customer value
                - 📦 Total items purchased and spending trends also matter
                - ⏰ Recency plays a significant role in CLV predictions
                """)
            
            with insights_col2:
                st.info("""
                **Churn Drivers:**
                - ⏰ **Recency** is the top indicator - inactive customers are at highest risk
                - 🎯 RFM score captures overall customer health
                - 📅 Customer lifecycle stage affects churn probability
                """)
        else:
            st.info("💡 Feature importance data not available. Run `generate_shap_analysis.py` to generate SHAP insights.")
        
    except Exception as e:
        st.error(f"Error making predictions: {str(e)}")
        import traceback
        st.code(traceback.format_exc())
=======
    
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
>>>>>>> 7280125e493f1d43388fc483f697729f85ca0a19
