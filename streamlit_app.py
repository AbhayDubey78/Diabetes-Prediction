import os
import json
import pandas as pd
import numpy as np
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Set page config for a premium wide layout
st.set_page_config(
    page_title="Diabetes Risk & Diagnostic Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium styling (glassmorphism, subtle gradients, and custom container shadows)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main-title-container {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.15);
        position: relative;
        overflow: hidden;
    }
    .main-title-container::after {
        content: '';
        position: absolute;
        top: -50%;
        right: -30%;
        width: 300px;
        height: 300px;
        background: rgba(255,255,255,0.05);
        border-radius: 50%;
    }
    
    .card {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.05);
    }
    
    .metric-card {
        background: linear-gradient(135deg, rgba(30, 60, 114, 0.1) 0%, rgba(42, 82, 152, 0.05) 100%);
        border-radius: 12px;
        border-left: 5px solid #1e3c72;
        padding: 1.25rem;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1e3c72;
        margin: 0.5rem 0;
    }
    
    .metric-label {
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #666;
        font-weight: 600;
    }

    .risk-high {
        background: linear-gradient(135deg, #ff4e50 0%, #f9d423 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        font-weight: 700;
        box-shadow: 0 8px 24px rgba(255, 78, 80, 0.3);
    }
    
    .risk-low {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        font-weight: 700;
        box-shadow: 0 8px 24px rgba(17, 153, 142, 0.3);
    }
    
    .recommendation-item {
        background-color: rgba(30, 60, 114, 0.05);
        border-radius: 8px;
        padding: 10px 15px;
        margin-bottom: 8px;
        border-left: 4px solid #1e3c72;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# 1. LOAD MODEL & METADATA
# ----------------------------------------------------
MODEL_FILE = "diabetes_model.pkl"
METRICS_FILE = "model_metrics.json"
SUMMARY_FILE = "dataset_summary.json"
DATASET_FILE = "Diabetes_Prediction_Dataset.csv"

@st.cache_resource
def load_model_data():
    if os.path.exists(MODEL_FILE):
        try:
            return joblib.load(MODEL_FILE)
        except Exception as e:
            st.error(f"Error loading model: {e}")
    return None

@st.cache_data
def load_dataset():
    if os.path.exists(DATASET_FILE):
        try:
            return pd.read_csv(DATASET_FILE)
        except Exception as e:
            st.error(f"Error loading dataset: {e}")
    return None

model_data = load_model_data()

# Read metadata files
metrics_data = None
if os.path.exists(METRICS_FILE):
    with open(METRICS_FILE, "r") as f:
        metrics_data = json.load(f)

summary_data = None
if os.path.exists(SUMMARY_FILE):
    with open(SUMMARY_FILE, "r") as f:
        summary_data = json.load(f)

# ----------------------------------------------------
# HEADER RENDER
# ----------------------------------------------------
st.markdown("""
<div class="main-title-container">
    <h1 style='margin:0; font-size: 2.8rem; font-weight:800;'>🩺 Diabetes Prediction & Diagnostics Portal</h1>
    <p style='margin:5px 0 0 0; opacity:0.85; font-size: 1.1rem;'>AI-Powered Risk Stratification and Clinical Intelligence Platform</p>
</div>
""", unsafe_allow_html=True)

if model_data is None:
    st.error("⚠️ Trained model file `diabetes_model.pkl` not found. Please run the training script first to initialize the backend model.")
    st.stop()

# ----------------------------------------------------
# SIDEBAR - INPUT PATIENT FEATURES
# ----------------------------------------------------
st.sidebar.markdown("<h2 style='text-align: center; color: #1e3c72; font-weight: 700; margin-top: 0;'>Patient Information</h2>", unsafe_allow_html=True)
st.sidebar.markdown("Use the controls below to input clinical observations and demographic factors.")

# Gender Selection
gender_map = model_data["mappings"]["gender"]
gender_options = list(gender_map.keys())
selected_gender = st.sidebar.selectbox("Gender", options=gender_options, index=1) # Default Female

# Age Slider
selected_age = st.sidebar.slider("Age (years)", min_value=1, max_value=120, value=48, step=1)

# BMI Input
selected_bmi = st.sidebar.number_input(
    "Body Mass Index (BMI)", 
    min_value=10.0, 
    max_value=80.0, 
    value=29.4 if summary_data is None else round(summary_data["average_bmi"], 1), 
    step=0.1,
    help="Weight in kilograms divided by height in meters squared."
)

# Glucose Input
selected_glucose = st.sidebar.number_input(
    "Fasting Blood Glucose (mg/dL)", 
    min_value=50.0, 
    max_value=300.0, 
    value=144.4 if summary_data is None else round(summary_data["average_glucose"], 1), 
    step=1.0,
    help="Fastening plasma glucose test score."
)

# Blood Pressure Input
selected_bp = st.sidebar.number_input(
    "Blood Pressure (Systolic, mmHg)", 
    min_value=40.0, 
    max_value=220.0, 
    value=135.0 if summary_data is None else round(summary_data["average_bp"], 1), 
    step=1.0
)

# Cholesterol Input
selected_cholesterol = st.sidebar.number_input(
    "Total Cholesterol (mg/dL)", 
    min_value=100.0, 
    max_value=400.0, 
    value=221.4 if summary_data is None else round(summary_data["average_cholesterol"], 1), 
    step=1.0
)

# Insulin Input
selected_insulin = st.sidebar.number_input(
    "Insulin Level (μIU/mL)", 
    min_value=0.0, 
    max_value=1000.0, 
    value=157.8 if summary_data is None else round(summary_data["average_insulin"], 1), 
    step=1.0
)

# HbA1c Input
selected_hba1c = st.sidebar.number_input(
    "HbA1c Level (%)", 
    min_value=3.0, 
    max_value=15.0, 
    value=8.0 if summary_data is None else round(summary_data["average_hba1c"], 1), 
    step=0.1,
    help="Glycated hemoglobin percentage. Normal is below 5.7%, prediabetes is 5.7% to 6.4%, and diabetes is 6.5% or higher."
)

# Categorical Selectboxes
family_history_options = list(model_data["mappings"]["family_history"].keys())
selected_family_history = st.sidebar.selectbox("Family History of Diabetes", options=family_history_options)

activity_options = list(model_data["mappings"]["physical_activity"].keys())
selected_activity = st.sidebar.selectbox("Physical Activity Level", options=activity_options, index=1)

smoking_options = list(model_data["mappings"]["smoking_status"].keys())
selected_smoking = st.sidebar.selectbox("Smoking Status", options=smoking_options)

# Predict trigger
predict_clicked = st.sidebar.button("Run Prediction & Diagnostics", type="primary", use_container_width=True)

# ----------------------------------------------------
# DASHBOARD TABS Setup
# ----------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "🔮 Risk Prediction", 
    "📈 Model Diagnostics", 
    "📊 Dataset Explorer"
])

# ----------------------------------------------------
# TAB 1: PREDICTION DASHBOARD
# ----------------------------------------------------
with tab1:
    # Build feature row for prediction
    # Target map values
    gender_encoded = model_data["mappings"]["gender"][selected_gender]
    family_history_encoded = model_data["mappings"]["family_history"][selected_family_history]
    activity_encoded = model_data["mappings"]["physical_activity"][selected_activity]
    smoking_encoded = model_data["mappings"]["smoking_status"][selected_smoking]

    input_dict = {
        'Age': float(selected_age),
        'Gender': gender_encoded,
        'BMI': float(selected_bmi),
        'Glucose': float(selected_glucose),
        'Blood_Pressure': float(selected_bp),
        'Cholesterol': float(selected_cholesterol),
        'Insulin': float(selected_insulin),
        'HbA1c': float(selected_hba1c),
        'Smoking_Status': smoking_encoded,
        'Physical_Activity': activity_encoded,
        'Family_History': family_history_encoded
    }

    # Convert to DataFrame matching training columns order
    features_df = pd.DataFrame([input_dict], columns=model_data["features"])
    
    # Run prediction
    model = model_data["model"]
    prediction = int(model.predict(features_df)[0])
    probabilities = model.predict_proba(features_df)[0]
    confidence = float(probabilities[prediction])
    prob_diabetic = float(probabilities[1])

    # Display prediction results layout
    col_res_left, col_res_right = st.columns([1, 1.2])

    with col_res_left:
        st.markdown("<h3 style='margin-top:0;'>Prediction Outcome</h3>", unsafe_allow_html=True)
        
        if prediction == 1:
            st.markdown(f"""
            <div class="risk-high">
                <h4 style="margin: 0; font-size:1.4rem;">🚨 ELEVATED DIABETIC RISK</h4>
                <p style="margin: 5px 0 0 0; font-size: 0.95rem; font-weight: normal; opacity: 0.95;">
                    The clinical model has detected key metabolic and physiological markers highly associated with diabetes.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="risk-low">
                <h4 style="margin: 0; font-size:1.4rem;">✅ LOW DIABETIC RISK</h4>
                <p style="margin: 5px 0 0 0; font-size: 0.95rem; font-weight: normal; opacity: 0.95;">
                    The patient's current biomarkers and health parameters fall within typical healthy metabolic limits.
                </p>
            </div>
            """, unsafe_allow_html=True)

        # Plotly Gauge Chart for risk level
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob_diabetic * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Probability of Diabetes (%)", 'font': {'size': 18, 'family': 'Outfit'}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#444"},
                'bar': {'color': "#1e3c72" if prediction == 0 else "#ff4e50"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "rgba(0,0,0,0.1)",
                'steps': [
                    {'range': [0, 40], 'color': 'rgba(56, 239, 125, 0.2)'},
                    {'range': [40, 70], 'color': 'rgba(249, 212, 35, 0.2)'},
                    {'range': [70, 100], 'color': 'rgba(255, 78, 80, 0.2)'}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': prob_diabetic * 100
                }
            }
        ))
        
        fig_gauge.update_layout(
            height=280, 
            margin=dict(l=20, r=20, t=40, b=20),
            font={'family': "Outfit"},
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_res_right:
        st.markdown("<h3 style='margin-top:0;'>Diagnostic Insights & Actionable Feedback</h3>", unsafe_allow_html=True)
        
        # Risk assessment feedback logic
        recommendations = []
        if prediction == 1:
            recommendations.append("🏥 **Medical Consult:** We highly recommend scheduling an appointment with a healthcare professional for a formal clinical evaluation and HbA1c verification.")
            if selected_glucose > 140 or selected_hba1c > 6.5:
                recommendations.append("🩸 **Blood Sugar Management:** Your glucose and/or HbA1c levels are elevated. Consider monitoring your daily intake of refined carbohydrates, sugars, and consult a nutritionist.")
            if selected_bmi > 25:
                recommendations.append("⚖️ **Weight Management:** Managing body weight through balanced nutrition and consulting a dietitian can significantly help control metabolic risks.")
            if activity_encoded == 0:
                recommendations.append("🏃 **Physical Inactivity:** Try to introduce light exercise, such as brisk walking for 30 minutes daily, to improve insulin sensitivity.")
        else:
            recommendations.append("🌟 Keep maintaining your healthy lifestyle habits! Periodic clinical checkups are still encouraged.")
            if selected_bmi > 25:
                recommendations.append("⚖️ **BMI Focus:** Your overall risk is low, but your BMI is elevated. Consider a balanced fitness and nutrition plan to maintain long-term metabolic health.")
            if selected_smoking == "Current":
                recommendations.append("🚭 **Tobacco Risk:** Smoking increases long-term cardiovascular risks associated with diabetes. Quitting smoking can significantly boost your overall health profile.")
            if activity_encoded < 2:
                recommendations.append("🏃 **Activity Boost:** Increasing regular cardiovascular physical activity can help keep your blood pressure and blood sugar in optimal ranges.")

        for rec in recommendations:
            st.markdown(f'<div class="recommendation-item">{rec}</div>', unsafe_allow_html=True)
            
        # Feature Breakdown metrics
        st.markdown("<h4 style='margin-top:1.5rem;'>Key Patient Metrics Comparison</h4>", unsafe_allow_html=True)
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.metric(label="Patient Glucose", value=f"{selected_glucose} mg/dL", delta=f"{round(selected_glucose - 144.4, 1)} vs Avg" if summary_data else None, delta_color="inverse")
        with col_m2:
            st.metric(label="Patient HbA1c", value=f"{selected_hba1c} %", delta=f"{round(selected_hba1c - 8.0, 1)} vs Avg" if summary_data else None, delta_color="inverse")
        with col_m3:
            st.metric(label="Patient BMI", value=f"{selected_bmi}", delta=f"{round(selected_bmi - 29.4, 1)} vs Avg" if summary_data else None, delta_color="inverse")

# ----------------------------------------------------
# TAB 2: MODEL PERFORMANCE
# ----------------------------------------------------
with tab2:
    st.markdown("<h3 style='margin-top:0;'>Machine Learning Model Architecture</h3>", unsafe_allow_html=True)
    st.markdown("This dashboard leverages a **Decision Tree Classifier** optimized via pruning (Max Depth = 5) to ensure excellent predictive performance alongside absolute explainability.")

    if metrics_data:
        # Render Metrics Grid
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        with m_col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Model Accuracy</div>
                <div class="metric-value">{metrics_data['accuracy']:.2%}</div>
                <div style="font-size:0.85rem; color:#666;">Overall prediction correctness</div>
            </div>
            """, unsafe_allow_html=True)
        with m_col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Precision</div>
                <div class="metric-value">{metrics_data['precision']:.2%}</div>
                <div style="font-size:0.85rem; color:#666;">Reliability of high-risk labels</div>
            </div>
            """, unsafe_allow_html=True)
        with m_col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Recall (Sensitivity)</div>
                <div class="metric-value">{metrics_data['recall']:.2%}</div>
                <div style="font-size:0.85rem; color:#666;">Ability to find all true cases</div>
            </div>
            """, unsafe_allow_html=True)
        with m_col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">F1-Score</div>
                <div class="metric-value">{metrics_data['f1_score']:.2%}</div>
                <div style="font-size:0.85rem; color:#666;">Harmonic mean of precision & recall</div>
            </div>
            """, unsafe_allow_html=True)

        col_diagnostics_left, col_diagnostics_right = st.columns([1.2, 1])

        with col_diagnostics_left:
            st.markdown("<h4>Feature Importance Breakdown</h4>", unsafe_allow_html=True)
            # Create interactive feature importance plot
            importances_df = pd.DataFrame(metrics_data["feature_importances"])
            # Sort for plotting
            importances_df = importances_df.sort_values(by="importance", ascending=True)
            
            fig_importance = px.bar(
                importances_df, 
                x="importance", 
                y="feature", 
                orientation="h",
                title="Which features have the most predictive power?",
                labels={"importance": "Gini Importance Score", "feature": "Clinical Variable"},
                color="importance",
                color_continuous_scale=px.colors.sequential.Viridis
            )
            fig_importance.update_layout(
                font={"family": "Outfit"},
                margin=dict(l=20, r=20, t=50, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_importance, use_container_width=True)

        with col_diagnostics_right:
            st.markdown("<h4>Model Confusion Matrix (Validation Set)</h4>", unsafe_allow_html=True)
            cm = metrics_data["confusion_matrix"]
            
            cm_z = [[cm['tn'], cm['fp']], [cm['fn'], cm['tp']]]
            cm_x = ['Predicted Healthy', 'Predicted Diabetic']
            cm_y = ['Actual Healthy', 'Actual Diabetic']
            
            # Confusion matrix heatmap
            fig_cm = px.imshow(
                cm_z,
                x=cm_x,
                y=cm_y,
                text_auto=True,
                color_continuous_scale=px.colors.sequential.Blues,
                title="Confusion Matrix Values"
            )
            fig_cm.update_layout(
                font={"family": "Outfit"},
                margin=dict(l=20, r=20, t=50, b=20),
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_cm, use_container_width=True)
    else:
        st.warning("⚠️ Model metrics could not be loaded from `model_metrics.json`. Run `train_model.py` to recreate metrics.")

# ----------------------------------------------------
# TAB 3: DATASET SUMMARY EXPLORER
# ----------------------------------------------------
with tab3:
    st.markdown("<h3 style='margin-top:0;'>Cleaned Dataset Insights</h3>", unsafe_allow_html=True)
    
    if summary_data:
        # Display high-level stats cards
        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        with col_s1:
            st.metric(label="Total Patient Profiles", value=f"{summary_data['total_records']:,}")
        with col_s2:
            st.metric(label="Diabetic Cohort Size", value=f"{summary_data['diabetic_count']:,}")
        with col_s3:
            st.metric(label="Healthy Cohort Size", value=f"{summary_data['non_diabetic_count']:,}")
        with col_s4:
            st.metric(label="Average Cohort Age", value=f"{summary_data['average_age']:.1f} years")

    # Plotly interactive data explorer
    df_raw = load_dataset()
    if df_raw is not None:
        st.markdown("<h4>Interactive Feature Distribution Viewer</h4>", unsafe_allow_html=True)
        st.markdown("Examine clinical variable distributions and how they differ between Healthy and Diabetic patients.")
        
        selectable_features = [
            'Glucose', 'HbA1c', 'BMI', 'Age', 'Blood_Pressure', 
            'Cholesterol', 'Insulin'
        ]
        chosen_feature = st.selectbox("Select clinical feature to visualize:", options=selectable_features)
        
        # Create a beautiful histogram comparing groups
        fig_dist = px.histogram(
            df_raw, 
            x=chosen_feature, 
            color="Diabetes",
            barmode="overlay",
            marginal="box",
            title=f"Distribution of {chosen_feature} grouped by Diabetes outcome",
            labels={"Diabetes": "Diabetes Status"},
            color_discrete_map={"Yes": "#ff4e50", "No": "#11998e"}
        )
        fig_dist.update_layout(
            font={"family": "Outfit"},
            margin=dict(l=20, r=20, t=50, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Sample dataset preview
        with st.expander("🔍 View sample raw dataset records"):
            st.dataframe(df_raw.head(100), use_container_width=True)
    else:
        st.info("💡 Load the raw file `Diabetes_Prediction_Dataset.csv` into the directory for full interactive distributions charts.")

# Footer info
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #888; font-size: 0.85rem;'>Developed for clinical diagnostics assessment. Disclaimer: This machine learning tool is for informational purposes only and does not replace medical advice.</p>", 
    unsafe_allow_html=True
)
