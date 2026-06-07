import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional healthcare theme
st.markdown("""
<style>
    /* Global Styles */
    .main {
        background-color: #f0f4f8;
    }
    .stApp {
        background-color: #f0f4f8;
    }
    
    /* Typography */
    h1, h2, h3, h4, h5, h6 {
        color: #1a365d;
        font-weight: 600;
    }
    
    /* Metric Cards */
    .metric-card {
        background: white;
        padding: 25px;
        border-radius: 16px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.07);
        margin: 15px 0;
        border: 1px solid #e2e8f0;
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        box-shadow: 0 8px 15px rgba(0,0,0,0.1);
        transform: translateY(-2px);
    }
    
    /* Risk Indicators */
    .risk-high {
        background: linear-gradient(135deg, #fc8181 0%, #f56565 100%);
        color: white;
        padding: 30px;
        border-radius: 16px;
        box-shadow: 0 8px 16px rgba(245, 101, 101, 0.3);
        border: 2px solid #fc8181;
    }
    
    .risk-low {
        background: linear-gradient(135deg, #68d391 0%, #48bb78 100%);
        color: white;
        padding: 30px;
        border-radius: 16px;
        box-shadow: 0 8px 16px rgba(72, 187, 120, 0.3);
        border: 2px solid #68d391;
    }
    
    /* Info Cards */
    .info-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid #4299e1;
        margin: 15px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    
    /* Button Styling */
    .stButton>button {
        background: linear-gradient(135deg, #4299e1 0%, #3182ce 100%);
        color: white;
        border-radius: 12px;
        padding: 14px 28px;
        font-weight: 600;
        font-size: 16px;
        border: none;
        box-shadow: 0 4px 6px rgba(66, 153, 225, 0.3);
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #3182ce 0%, #2b6cb0 100%);
        box-shadow: 0 6px 12px rgba(66, 153, 225, 0.4);
        transform: translateY(-2px);
    }
    
    /* Input Fields */
    .stNumberInput>div>div>input,
    .stTextInput>div>div>input {
        border-radius: 8px;
        border: 2px solid #e2e8f0;
        padding: 12px;
    }
    
    .stNumberInput>div>div>input:focus,
    .stTextInput>div>div>input:focus {
        border-color: #4299e1;
        box-shadow: 0 0 0 3px rgba(66, 153, 225, 0.1);
    }
    
    /* Professional Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        padding: 0;
        box-shadow: 4px 0 15px rgba(0,0,0,0.1);
    }
    
    [data-testid="stSidebar"] > div:first-child {
        background: transparent;
    }
    
    [data-testid="stSidebar"] .css-17lntkn {
        background: transparent;
    }
    
    [data-testid="stSidebar"] [role="navigation"] {
        background: transparent;
    }
    
    /* Sidebar text color */
    [data-testid="stSidebar"] p, 
    [data-testid="stSidebar"] label, 
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4 {
        color: white !important;
    }
    
    /* Radio button styling in sidebar */
    [data-testid="stSidebar"] .stRadio > label {
        background: rgba(255, 255, 255, 0.15);
        border: 2px solid rgba(255, 255, 255, 0.3);
        border-radius: 12px;
        padding: 16px 20px;
        margin: 10px 0;
        color: white !important;
        font-weight: 600;
        font-size: 15px;
        transition: all 0.3s ease;
        backdrop-filter: blur(10px);
    }
    
    [data-testid="stSidebar"] .stRadio > label:hover {
        background: rgba(255, 255, 255, 0.25);
        border-color: rgba(255, 255, 255, 0.5);
        transform: translateX(5px);
    }
    
    [data-testid="stSidebar"] .stRadio > [data-baseweb="radio"] {
        color: white !important;
    }
    
    /* Metrics styling */
    [data-testid="stMetric"] {
        background: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        border: 1px solid #e2e8f0;
    }
    
    /* Dataframe styling */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }
    
    /* Progress bar styling */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #4299e1 0%, #667eea 100%);
    }
    
    /* Divider styling */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #e2e8f0, transparent);
        margin: 30px 0;
    }
</style>
""", unsafe_allow_html=True)

# Load models and scaler
@st.cache_resource
def load_models():
    """Load trained models and scaler"""
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    
    try:
        logistic_model = joblib.load(os.path.join(models_dir, 'logistic_regression.pkl'))
        svm_model = joblib.load(os.path.join(models_dir, 'svm.pkl'))
        rf_model = joblib.load(os.path.join(models_dir, 'random_forest.pkl'))
        xgb_model = joblib.load(os.path.join(models_dir, 'xgboost.pkl'))
        scaler = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
        
        return {
            'Logistic Regression': logistic_model,
            'SVM': svm_model,
            'Random Forest': rf_model,
            'XGBoost': xgb_model
        }, scaler
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

# Feature importance data
feature_importance = {
    'Glucose': 33.93,
    'BMI': 17.14,
    'Age': 12.80,
    'DiabetesPedigreeFunction': 10.60,
    'Pregnancies': 7.10,
    'Insulin': 6.46,
    'BloodPressure': 6.16,
    'SkinThickness': 5.81
}

# Model performance data
model_performance = {
    'Logistic Regression': {'Accuracy': 0.7078, 'Precision': 0.6000, 'Recall': 0.5000, 'ROC-AUC': 0.8081},
    'SVM': {'Accuracy': 0.7078, 'Precision': 0.5849, 'Recall': 0.5741, 'ROC-AUC': 0.7800},
    'Random Forest': {'Accuracy': 0.7403, 'Precision': 0.6667, 'Recall': 0.5185, 'ROC-AUC': 0.8193},
    'XGBoost': {'Accuracy': 0.7468, 'Precision': 0.6415, 'Recall': 0.6296, 'ROC-AUC': 0.8237}
}

# Header section
def render_header():
    """Render professional header"""
    st.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%); 
                padding: 40px; border-radius: 20px; margin-bottom: 35px; 
                box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3); border: 2px solid rgba(255,255,255,0.2);'>
        <h1 style='color: white; margin: 0; font-size: 3em; font-weight: 700; text-shadow: 2px 2px 4px rgba(0,0,0,0.2);'>🏥 Diabetes Prediction System</h1>
        <p style='color: rgba(255,255,255,0.95); margin: 15px 0 0 0; font-size: 1.4em; font-weight: 400;'>
            AI-Powered Healthcare Analytics • Machine Learning • Early Detection
        </p>
    </div>
    """, unsafe_allow_html=True)

# Sidebar navigation
def render_sidebar():
    """Render sidebar with navigation"""
    with st.sidebar:
        st.markdown("""
        <div style='padding: 35px 25px; text-align: center; border-bottom: 2px solid rgba(255,255,255,0.3); background: rgba(255,255,255,0.1);'>
            <h1 style='color: white; margin: 0; font-size: 2em; font-weight: 700; text-shadow: 2px 2px 4px rgba(0,0,0,0.2);'>🏥 Diabetes AI</h1>
            <p style='color: rgba(255,255,255,0.9); margin: 10px 0 0 0; font-size: 1em; font-weight: 500;'>Prediction System</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<div style='padding: 25px;'>", unsafe_allow_html=True)
        
        page = st.radio(
            "Navigation",
            ["🏠 Home", "🔮 Prediction", "📊 Dashboard", "ℹ️ About"],
            label_visibility="collapsed"
        )
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.markdown("""
        <div style='padding: 25px; background: rgba(255,255,255,0.2); 
                    border-radius: 16px; margin: 25px; border: 2px solid rgba(255,255,255,0.3); 
                    backdrop-filter: blur(10px); box-shadow: 0 8px 16px rgba(0,0,0,0.1);'>
            <h3 style='color: white; margin: 0 0 20px 0; font-size: 1.2em; font-weight: 600;'>📊 Quick Stats</h3>
            <div style='color: rgba(255,255,255,0.95); line-height: 2.2; font-size: 0.95em;'>
                <div>📈 <strong>Dataset:</strong> 768 samples</div>
                <div>🎯 <strong>Accuracy:</strong> 74.68%</div>
                <div>🤖 <strong>Models:</strong> 4 algorithms</div>
                <div>⚡ <strong>Features:</strong> 8 indicators</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style='padding: 25px; text-align: center; margin-top: 25px; background: rgba(255,255,255,0.1); border-radius: 12px;'>
            <p style='color: rgba(255,255,255,0.8); font-size: 0.9em; margin: 0; font-weight: 500;'>
                Built with ❤️<br>
                <span style='font-size: 0.85em; opacity: 0.9;'>Healthcare AI</span>
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        return page

# Home page
def render_home():
    """Render home page"""
    st.markdown("""
    <div class='metric-card' style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none;'>
        <h2 style='color: white; margin: 0 0 15px 0; font-size: 2em;'>Welcome to the Diabetes Prediction System</h2>
        <p style='font-size: 1.15em; color: rgba(255,255,255,0.95); line-height: 1.6;'>
            This advanced machine learning system uses state-of-the-art algorithms to predict 
            the likelihood of diabetes based on medical indicators. Our models are trained on 
            the renowned Pima Indians Diabetes dataset from the UCI Machine Learning Repository.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class='metric-card' style='text-align: center; background: linear-gradient(135deg, #4299e1 0%, #3182ce 100%); color: white; border: none;'>
            <h1 style='color: white; margin: 0; font-size: 3em; font-weight: 700;'>768</h1>
            <p style='color: rgba(255,255,255,0.9); margin: 10px 0 0 0; font-size: 1.1em; font-weight: 500;'>Training Samples</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='metric-card' style='text-align: center; background: linear-gradient(135deg, #48bb78 0%, #38a169 100%); color: white; border: none;'>
            <h1 style='color: white; margin: 0; font-size: 3em; font-weight: 700;'>74.68%</h1>
            <p style='color: rgba(255,255,255,0.9); margin: 10px 0 0 0; font-size: 1.1em; font-weight: 500;'>Best Accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class='metric-card' style='text-align: center; background: linear-gradient(135deg, #ed8936 0%, #dd6b20 100%); color: white; border: none;'>
            <h1 style='color: white; margin: 0; font-size: 3em; font-weight: 700;'>4</h1>
            <p style='color: rgba(255,255,255,0.9); margin: 10px 0 0 0; font-size: 1.1em; font-weight: 500;'>ML Models</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
    <div class='info-card' style='background: linear-gradient(135deg, #e6fffa 0%, #b2f5ea 100%); border-left-color: #38b2ac;'>
        <h3 style='color: #234e52; margin: 0 0 15px 0; font-size: 1.3em;'>🎯 Key Features</h3>
        <ul style='color: #2c7a7b; line-height: 2; font-size: 1.05em;'>
            <li><strong>Multiple Algorithms:</strong> Logistic Regression, SVM, Random Forest, XGBoost</li>
            <li><strong>Comprehensive Metrics:</strong> Accuracy, Precision, Recall, F1-Score, ROC-AUC</li>
            <li><strong>Real-time Predictions:</strong> Instant analysis with confidence scores</li>
            <li><strong>Feature Importance:</strong> Understand which factors matter most</li>
            <li><strong>Professional UI:</strong> Healthcare-themed, user-friendly interface</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Prediction page
def render_prediction(models, scaler):
    """Render prediction page"""
    st.markdown("""
    <div class='metric-card' style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none;'>
        <h2 style='color: white; margin: 0 0 15px 0; font-size: 2em;'>🔮 Diabetes Risk Prediction</h2>
        <p style='font-size: 1.1em; color: rgba(255,255,255,0.95); line-height: 1.6;'>
            Enter the patient's medical measurements below to get an instant diabetes risk assessment.
            Our ensemble of machine learning models will analyze the data and provide a comprehensive prediction.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<h3 style='color: #1a365d; margin: 20px 0 25px 0; font-size: 1.5em; text-align: center;'>👤 Patient Information</h3>", unsafe_allow_html=True)
    
    st.markdown("""
    <div style='background: white; padding: 30px; border-radius: 16px; 
                box-shadow: 0 4px 6px rgba(0,0,0,0.07); border: 1px solid #e2e8f0; margin-bottom: 25px;'>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        pregnancies = st.number_input(
            "Pregnancies",
            min_value=0,
            max_value=20,
            value=1,
            help="Number of times the patient has been pregnant",
            key="pregnancies"
        )
        
        glucose = st.number_input(
            "Glucose Level (mg/dL)",
            min_value=0,
            max_value=200,
            value=120,
            help="Plasma glucose concentration after 2 hours in an oral glucose tolerance test",
            key="glucose"
        )
        
        blood_pressure = st.number_input(
            "Blood Pressure (mm Hg)",
            min_value=0,
            max_value=150,
            value=70,
            help="Diastolic blood pressure (mm Hg)",
            key="blood_pressure"
        )
        
        skin_thickness = st.number_input(
            "Skin Thickness (mm)",
            min_value=0,
            max_value=100,
            value=25,
            help="Triceps skin fold thickness (mm)",
            key="skin_thickness"
        )
    
    with col2:
        insulin = st.number_input(
            "Insulin Level (mu U/mL)",
            min_value=0,
            max_value=900,
            value=100,
            help="2-Hour serum insulin (mu U/mL)",
            key="insulin"
        )
        
        bmi = st.number_input(
            "BMI (kg/m²)",
            min_value=0.0,
            max_value=70.0,
            value=28.5,
            help="Body mass index (weight in kg/(height in m)²)",
            key="bmi"
        )
        
        dpf = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            max_value=3.0,
            value=0.5,
            help="Diabetes pedigree function (a function which scores likelihood of diabetes based on family history)",
            key="dpf"
        )
        
        age = st.number_input(
            "Age (years)",
            min_value=0,
            max_value=120,
            value=35,
            help="Age in years",
            key="age"
        )
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🔍 Analyze & Predict", width='stretch', type="primary"):
            with st.spinner("Analyzing patient data with ML models..."):
                # Prepare input data
                input_data = pd.DataFrame({
                    'Pregnancies': [pregnancies],
                    'Glucose': [glucose],
                    'BloodPressure': [blood_pressure],
                    'SkinThickness': [skin_thickness],
                    'Insulin': [insulin],
                    'BMI': [bmi],
                    'DiabetesPedigreeFunction': [dpf],
                    'Age': [age]
                })
                
                # Scale the input
                input_scaled = scaler.transform(input_data)
                
                # Get predictions from all models
                predictions = {}
                for name, model in models.items():
                    pred = model.predict(input_scaled)[0]
                    prob = model.predict_proba(input_scaled)[0][1]
                    predictions[name] = {
                        'prediction': pred,
                        'probability': prob
                    }
                
                # Calculate ensemble prediction (average probability)
                avg_prob = np.mean([p['probability'] for p in predictions.values()])
                ensemble_pred = 1 if avg_prob > 0.5 else 0
                
                # Display results
                st.markdown("---")
                
                if ensemble_pred == 1:
                    st.markdown(f"""
                    <div class='risk-high'>
                        <h2 style='margin: 0; font-size: 2em; font-weight: 700;'>⚠️ High Diabetes Risk</h2>
                        <p style='font-size: 1.5em; margin: 15px 0 0 0; font-weight: 600;'>
                            Probability: {avg_prob:.1%}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("""
                    <div class='info-card' style='background: linear-gradient(135deg, #fff5f5 0%, #fed7d7 100%); border-left-color: #fc8181;'>
                        <h3 style='color: #c53030; margin: 0 0 15px 0; font-size: 1.3em;'>📋 Recommendations</h3>
                        <ul style='color: #9b2c2c; line-height: 2; font-size: 1.05em;'>
                            <li>Consult a healthcare professional immediately</li>
                            <li>Get a comprehensive diabetes screening test</li>
                            <li>Monitor blood glucose levels regularly</li>
                            <li>Adopt a healthy diet and exercise routine</li>
                            <li>Review family history with a doctor</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class='risk-low'>
                        <h2 style='margin: 0; font-size: 2em; font-weight: 700;'>✅ Low Diabetes Risk</h2>
                        <p style='font-size: 1.5em; margin: 15px 0 0 0; font-weight: 600;'>
                            Probability: {avg_prob:.1%}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("""
                    <div class='info-card' style='background: linear-gradient(135deg, #f0fff4 0%, #c6f6d5 100%); border-left-color: #48bb78;'>
                        <h3 style='color: #276749; margin: 0 0 15px 0; font-size: 1.3em;'>💡 Health Tips</h3>
                        <ul style='color: #2f855a; line-height: 2; font-size: 1.05em;'>
                            <li>Maintain a healthy weight and BMI</li>
                            <li>Exercise regularly (at least 150 minutes per week)</li>
                            <li>Eat a balanced diet rich in fruits and vegetables</li>
                            <li>Limit sugar and processed foods</li>
                            <li>Get regular check-ups as recommended</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Show individual model predictions
                st.markdown("---")
                st.markdown("<h3 style='color: #1a365d; margin: 20px 0 15px 0; font-size: 1.5em;'>🤖 Individual Model Predictions</h3>", unsafe_allow_html=True)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    for name, pred in list(predictions.items())[:2]:
                        risk_level = "High Risk" if pred['prediction'] == 1 else "Low Risk"
                        color = "#fc8181" if pred['prediction'] == 1 else "#48bb78"
                        bg_color = "#fff5f5" if pred['prediction'] == 1 else "#f0fff4"
                        st.markdown(f"""
                        <div style='background: {bg_color}; padding: 20px; border-radius: 12px; 
                                    border-left: 5px solid {color}; margin: 15px 0; box-shadow: 0 2px 4px rgba(0,0,0,0.05);'>
                            <strong style='font-size: 1.1em; color: #1a365d;'>{name}</strong><br>
                            <span style='color: #4a5568; font-size: 0.95em;'>Risk: {risk_level}</span><br>
                            <span style='color: #4a5568; font-size: 0.95em;'>Confidence: {pred['probability']:.1%}</span>
                        </div>
                        """, unsafe_allow_html=True)
                
                with col2:
                    for name, pred in list(predictions.items())[2:]:
                        risk_level = "High Risk" if pred['prediction'] == 1 else "Low Risk"
                        color = "#fc8181" if pred['prediction'] == 1 else "#48bb78"
                        bg_color = "#fff5f5" if pred['prediction'] == 1 else "#f0fff4"
                        st.markdown(f"""
                        <div style='background: {bg_color}; padding: 20px; border-radius: 12px; 
                                    border-left: 5px solid {color}; margin: 15px 0; box-shadow: 0 2px 4px rgba(0,0,0,0.05);'>
                            <strong style='font-size: 1.1em; color: #1a365d;'>{name}</strong><br>
                            <span style='color: #4a5568; font-size: 0.95em;'>Risk: {risk_level}</span><br>
                            <span style='color: #4a5568; font-size: 0.95em;'>Confidence: {pred['probability']:.1%}</span>
                        </div>
                        """, unsafe_allow_html=True)
                
                # Show probability bar
                st.markdown("---")
                st.markdown("<h3 style='color: #1a365d; margin: 20px 0 15px 0; font-size: 1.5em;'>📊 Ensemble Confidence</h3>", unsafe_allow_html=True)
                st.progress(avg_prob)
                st.markdown(f"<p style='text-align: center; color: #4a5568; font-size: 1.1em; font-weight: 500;'>Diabetes Probability: {avg_prob:.1%}</p>", unsafe_allow_html=True)

# Dashboard page
def render_dashboard():
    """Render dashboard page"""
    st.markdown("""
    <div class='metric-card' style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none;'>
        <h2 style='color: white; margin: 0 0 15px 0; font-size: 2em;'>📊 Model Performance Dashboard</h2>
        <p style='font-size: 1.1em; color: rgba(255,255,255,0.95); line-height: 1.6;'>
            Comprehensive analysis of all machine learning models trained on the Pima Indians Diabetes dataset.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Model performance metrics
    st.markdown("<h3 style='color: #1a365d; margin: 20px 0 15px 0; font-size: 1.5em;'>🎯 Model Comparison</h3>", unsafe_allow_html=True)
    
    performance_df = pd.DataFrame(model_performance).T
    performance_df.columns = ['Accuracy', 'Precision', 'Recall', 'ROC-AUC']
    
    st.dataframe(
        performance_df.style.format("{:.4f}").background_gradient(cmap='Blues', axis=0),
        width='stretch'
    )
    
    # Feature importance
    st.markdown("---")
    st.markdown("<h3 style='color: #1a365d; margin: 20px 0 15px 0; font-size: 1.5em;'>🔍 Feature Importance Analysis</h3>", unsafe_allow_html=True)
    
    feature_df = pd.DataFrame(list(feature_importance.items()), columns=['Feature', 'Importance'])
    feature_df = feature_df.sort_values('Importance', ascending=False)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(feature_df)))
        bars = ax.barh(feature_df['Feature'], feature_df['Importance'], color=colors)
        ax.set_xlabel('Importance (%)', fontsize=12)
        ax.set_ylabel('Features', fontsize=12)
        ax.set_title('Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels on bars
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2, 
                   f'{width:.1f}%', ha='left', va='center', fontsize=10)
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.markdown("""
        <div class='info-card'>
            <h4>Key Insights</h4>
            <ul>
                <li><strong>Glucose</strong> is the most important predictor (33.93%)</li>
                <li><strong>BMI</strong> and <strong>Age</strong> are strong indicators</li>
                <li>Medical measurements are more predictive than demographic factors</li>
                <li>Feature importance helps understand model decisions</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Dataset statistics
    st.markdown("---")
    st.markdown("<h3 style='color: #1a365d; margin: 20px 0 15px 0; font-size: 1.5em;'>📈 Dataset Statistics</h3>", unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Samples", "768")
    with col2:
        st.metric("Training Set", "614 (80%)")
    with col3:
        st.metric("Test Set", "154 (20%)")
    with col4:
        st.metric("Features", "8")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("No Diabetes", "500 (65.1%)")
    with col2:
        st.metric("Diabetes", "268 (34.9%)")
    
    # Best model highlight
    st.markdown("---")
    st.markdown("<h3 style='color: #1a365d; margin: 20px 0 15px 0; font-size: 1.5em;'>🏆 Best Performing Model: XGBoost</h3>", unsafe_allow_html=True)
    
    st.markdown("""
    <div style='background: linear-gradient(135deg, #c6f6d5 0%, #9ae6b4 100%); 
                padding: 30px; border-radius: 20px; border: 3px solid #48bb78; 
                box-shadow: 0 8px 16px rgba(72, 187, 120, 0.2);'>
        <h4 style='color: #22543d; margin: 0 0 25px 0; font-size: 1.4em; font-weight: 700;'>XGBoost Model Performance</h4>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Accuracy", "74.68%", delta="Best Model")
    with col2:
        st.metric("ROC-AUC", "0.8237")
    with col3:
        st.metric("Precision", "64.15%")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Recall", "62.96%")
    with col2:
        st.metric("F1-Score", "63.55%")

# About page
def render_about():
    """Render about page"""
    st.markdown("""
    <div class='metric-card' style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none;'>
        <h2 style='color: white; margin: 0 0 15px 0; font-size: 2em;'>ℹ️ About This Project</h2>
        <p style='font-size: 1.1em; color: rgba(255,255,255,0.95); line-height: 1.6;'>
            A comprehensive machine learning system for diabetes prediction using state-of-the-art algorithms.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class='info-card' style='background: linear-gradient(135deg, #ebf8ff 0%, #bee3f8 100%); border-left-color: #4299e1;'>
            <h3 style='color: #2b6cb0; margin: 0 0 15px 0; font-size: 1.3em;'>🎯 Project Overview</h3>
            <p style='color: #2c5282; line-height: 1.8; font-size: 1em;'>
                This project implements a machine learning system to predict diabetes based on 
                patient medical data. The system uses the Pima Indians Diabetes dataset from the 
                UCI Machine Learning Repository and employs multiple classification algorithms 
                to achieve accurate predictions.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class='info-card' style='background: linear-gradient(135deg, #faf5ff 0%, #e9d8fd 100%); border-left-color: #9f7aea;'>
            <h3 style='color: #6b46c1; margin: 0 0 15px 0; font-size: 1.3em;'>📊 Dataset Information</h3>
            <ul style='color: #553c9a; line-height: 2; font-size: 1em;'>
                <li><strong>Source:</strong> UCI Machine Learning Repository</li>
                <li><strong>Name:</strong> Pima Indians Diabetes Dataset</li>
                <li><strong>Samples:</strong> 768 female patients</li>
                <li><strong>Features:</strong>8 medical measurements</li>
                <li><strong>Target:</strong> Diabetes diagnosis (binary)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='info-card' style='background: linear-gradient(135deg, #fff5f5 0%, #fed7d7 100%); border-left-color: #fc8181;'>
            <h3 style='color: #c53030; margin: 0 0 15px 0; font-size: 1.3em;'>🤖 Machine Learning Models</h3>
            <ul style='color: #9b2c2c; line-height: 2; font-size: 1em;'>
                <li><strong>Logistic Regression:</strong> Linear classifier for binary classification</li>
                <li><strong>SVM:</strong> Support Vector Machine with RBF kernel</li>
                <li><strong>Random Forest:</strong> Ensemble of decision trees</li>
                <li><strong>XGBoost:</strong> Gradient boosting framework</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class='info-card' style='background: linear-gradient(135deg, #f0fff4 0%, #c6f6d5 100%); border-left-color: #48bb78;'>
            <h3 style='color: #276749; margin: 0 0 15px 0; font-size: 1.3em;'>🔬 Data Preprocessing</h3>
            <ul style='color: #2f855a; line-height: 2; font-size: 1em;'>
                <li>Missing value imputation (median replacement)</li>
                <li>Outlier detection and handling (IQR method)</li>
                <li>Feature scaling (StandardScaler)</li>
                <li>Stratified train-test split (80-20)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
    <div class='info-card' style='background: linear-gradient(135deg, #fffaf0 0%, #feebc8 100%); border-left-color: #ed8936;'>
        <h3 style='color: #c05621; margin: 0 0 15px 0; font-size: 1.3em;'>📈 Model Evaluation Metrics</h3>
        <p style='color: #7b341e; line-height: 1.8; font-size: 1em;'>
            All models are evaluated using comprehensive metrics:
        </p>
        <ul style='color: #7b341e; line-height: 2; font-size: 1em;'>
            <li><strong>Accuracy:</strong> Overall correctness of predictions</li>
            <li><strong>Precision:</strong> Ability to avoid false positives</li>
            <li><strong>Recall:</strong> Ability to identify all positive cases</li>
            <li><strong>F1-Score:</strong> Harmonic mean of precision and recall</li>
            <li><strong>ROC-AUC:</strong> Area under the ROC curve (discrimination ability)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
    <div class='info-card' style='background: linear-gradient(135deg, #fefcbf 0%, #f6e05e 100%); border-left-color: #ecc94b;'>
        <h3 style='color: #975a16; margin: 0 0 15px 0; font-size: 1.3em;'>⚠️ Disclaimer</h3>
        <p style='color: #744210; line-height: 1.8; font-size: 1em;'>
            <strong>Important:</strong> This system is for educational and research purposes only. 
            The predictions provided by this system should not be used as a substitute for 
            professional medical advice, diagnosis, or treatment. Always consult with a qualified 
            healthcare provider for medical concerns.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
    <div style='text-align: center; padding: 30px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 16px; color: white;'>
        <p style='font-size: 1.1em; margin: 0 0 10px 0; font-weight: 600;'>
            <strong>Technologies Used:</strong> Python • Streamlit • scikit-learn • XGBoost • pandas • numpy • matplotlib • seaborn
        </p>
        <p style='color: rgba(255,255,255,0.9); font-size: 1em; margin: 0;'>
            Built with ❤️ for Healthcare AI
        </p>
    </div>
    """, unsafe_allow_html=True)

# Main application
def main():
    """Main application function"""
    # Load models
    models, scaler = load_models()
    
    if models is None or scaler is None:
        st.error("Failed to load models. Please ensure the models directory exists and contains trained model files.")
        st.stop()
    
    # Render header
    render_header()
    
    # Render sidebar and get selected page
    page = render_sidebar()
    
    # Render selected page
    if page == "🏠 Home":
        render_home()
    elif page == "🔮 Prediction":
        render_prediction(models, scaler)
    elif page == "📊 Dashboard":
        render_dashboard()
    elif page == "ℹ️ About":
        render_about()

# Run the application
if __name__ == "__main__":
    main()
