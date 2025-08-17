import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
import os

# Page configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load the model
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), 'notebook', 'model.pkl')
    with open(model_path, 'rb') as file:
        model = pickle.load(file)
    return model

model = load_model()

@st.cache_resource
def load_scaler():
    scaler_path = os.path.join(os.path.dirname(__file__), 'notebook', 'scaler.pkl')
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    return scaler

scaler = load_scaler()

# Custom CSS for clean styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        background: linear-gradient(135deg, #667eea, #764ba2, #e74c3c);
    }
    .section-box {
        background: #f8f9fa;
        padding: 1.5rem 1rem 1rem 1rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        border-left: 5px solid #e74c3c;
        box-shadow: 0 2px 8px rgba(231,76,60,0.04);
    }
    .predict-button {
        text-align: center;
        padding: 1rem 0;
    }
   
    .footer {
        text-align: center;
        padding: 2rem 0 1rem 0;
        color: #6c757d;
        font-size: 0.9em;
        border-top: 1px solid #e9ecef;
        margin-top: 3rem;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/home--v2.png", width=80)
    st.markdown("## 🏠 House Price Predictor")
    st.write("Enter your property details to get an instant price estimate powered by Machine Learning.")
    st.markdown("---")
    st.write("Built with ❤️ using Streamlit")

# Header
st.markdown("""
<div class="main-header">
    <h1>🏠 House Price Predictor</h1>
    <p style="margin: 0; font-size: 1.1em; opacity: 0.9;">Get instant price estimates for your property</p>
</div>
""", unsafe_allow_html=True)

# Input Section

st.markdown("### 📋 Property Details")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 🏗️ Basic Features")
    area = st.number_input(
        "Area (sq ft)", 
        min_value=500, 
        max_value=20000, 
        value=7500, 
        step=100,
        help="Enter the total area of the house in square feet"
    )
    bedrooms = st.selectbox(
        "Number of Bedrooms", 
        options=[1, 2, 3, 4, 5], 
        index=3,
        help="Select the number of bedrooms"
    )
    bathrooms = st.selectbox(
        "Number of Bathrooms", 
        options=[1, 2, 3], 
        index=1,
        help="Select the number of bathrooms"
    )
    stories = st.selectbox(
        "Number of Stories", 
        options=[1, 2, 3], 
        index=1,
        help="Select the number of floors/stories"
    )

with col2:
    st.markdown("#### 🛠️ Amenities & Location")
    mainroad = st.selectbox(
        "Main Road Access", 
        options=["No", "Yes"],
        help="Is the house connected to the main road?"
    )
    airconditioning = st.selectbox(
        "Air Conditioning", 
        options=["No", "Yes"],
        help="Does the house have air conditioning?"
    )
    parking = st.selectbox(
        "Parking Spaces", 
        options=[0, 1, 2, 3], 
        index=2,
        help="Number of available parking spaces"
    )
    prefarea = st.selectbox(
        "Preferred Area", 
        options=["No", "Yes"],
        help="Is the house in a preferred/premium area?"
    )
    furnishingstatus = st.selectbox(
        "Furnishing Status", 
        options=["Unfurnished", "Semi-furnished", "Furnished"],
        help="Current furnishing status of the house"
    )
st.markdown('</div>', unsafe_allow_html=True)

# Data preparation
mainroad_val = 1 if mainroad == "Yes" else 0
airconditioning_val = 1 if airconditioning == "Yes" else 0
prefarea_val = 1 if prefarea == "Yes" else 0
furnishing_map = {"Unfurnished": 0, "Semi-furnished": 1, "Furnished": 2}
furnishingstatus_val = furnishing_map[furnishingstatus]

new_data = pd.DataFrame([[area, bedrooms, bathrooms, stories,
                          mainroad_val, airconditioning_val, parking,
                          prefarea_val, furnishingstatus_val]],
                        columns=["area", "bedrooms", "bathrooms", "stories",
                                 "mainroad", "airconditioning", "parking",
                                 "prefarea", "furnishingstatus"])

# Prediction Section

st.markdown("###  Predict Price")
if st.button("Predict House Price", type="primary", use_container_width=True):
    with st.spinner("Calculating price prediction..."):
        scaled_data = scaler.transform(new_data)
        prediction = model.predict(scaled_data)
        prediction = np.expm1(prediction)
    st.markdown(f"""
    <div class="result-box">
        <h3 style="margin: 0 0 5px 0;"> Predicted House Price</h3>
        <h2 style="margin: 0; font-weight: bold;">Rs {prediction[0]:,.0f}</h2>
    </div>
    """, unsafe_allow_html=True)
    st.info(" This prediction is based on the features you provided and historical data patterns.")


# Property Summary
with st.expander("📊 Property Summary", expanded=False):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Area", f"{area:,} sq ft")
        st.metric("Bedrooms", bedrooms)
        st.metric("Bathrooms", bathrooms)
    with col2:
        st.metric("Stories", stories)
        st.metric("Parking", f"{parking} spaces")
        st.metric("Furnishing", furnishingstatus)
    with col3:
        st.metric("Main Road", mainroad)
        st.metric("AC", airconditioning)
        st.metric("Preferred Area", prefarea)

# Footer
st.markdown("""
<div class="footer">
    <p>Built with ❤️ using Streamlit | Powered by Machine Learning</p>
    <p><small>Predictions are estimates based on historical data and may vary from actual market prices</small></p>
</div>
""", unsafe_allow_html=True)
