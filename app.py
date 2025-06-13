import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
import os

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

# --- UI HEADER ---
st.markdown("""
    <h1 style='text-align: center; color: #1f77b4;'>🏠 House Price Prediction App</h1>
    <p style='text-align: center;'>Enter the house features below to estimate the price.</p>
    <hr style='border: 1px solid #ccc;' />
""", unsafe_allow_html=True)

# --- INPUT SECTION ---
st.markdown("###  Input House Features")

col1, col2 = st.columns(2)

with col1:
    area = st.number_input("📏 Area (sq ft)", value=7500.0)
    bedrooms = st.selectbox("🛏️ Bedrooms", [1, 2, 3, 4, 5], index=3)
    bathrooms = st.selectbox("🛁 Bathrooms", [1, 2, 3], index=1)
    stories = st.selectbox("🏢 Stories", [1, 2, 3], index=1)

with col2:
    mainroad = st.selectbox("🛣️ Main Road Access", ["No", "Yes"])
    airconditioning = st.selectbox("❄️ Air Conditioning", ["No", "Yes"])
    parking = st.selectbox("🚗 Parking Spaces", [0, 1, 2, 3], index=2)
    prefarea = st.selectbox("📍 Preferred Area", ["No", "Yes"])
    furnishingstatus = st.selectbox("🛋️ Furnishing Status", ["Unfurnished", "Semi-furnished", "Furnished"])

# --- DATA PREPARATION ---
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

# --- PREDICTION BUTTON ---
st.markdown("---")
if st.button("🔍 Predict House Price"):
    scaled_data = scaler.transform(new_data)
    prediction = model.predict(scaled_data)
    prediction = np.expm1(prediction)

    st.success(f"💰 **Predicted House Price:** ${prediction[0]:,.2f}")

# --- FOOTER ---
st.markdown("""
    <hr style='border: 1px solid #ddd;' />
    <p style='text-align: center; font-size: 0.9em; color: gray;'>Made with Streamlit | Prediction model powered by scikit-learn</p>
""", unsafe_allow_html=True)
