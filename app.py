import streamlit as st
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# --- PAGE SETUP ---
st.set_page_config(page_title="PCOS Diagnostic AI", page_icon="🩺", layout="wide")
st.title("🩺 PCOS Hybrid Diagnostic Dashboard")
st.markdown("Developed by **Debika Chakraborty** | Final Year BTech CSE")
st.markdown("---")

# --- LOAD MODELS ---
@st.cache_resource
def load_ai_models():
    # Ensure these filenames match your folder exactly
    rf = joblib.load('random_forest_model.pkl')
    cnn = load_model('pcos_model_final_92.keras')
    return rf, cnn

try:
    rf_model, cnn_model = load_ai_models()
except Exception as e:
    st.error(f"Error loading models: {e}")

# --- SIDEBAR: CLINICAL INPUTS ---
st.sidebar.header("📋 Patient Clinical Data")
age = st.sidebar.number_input("Age (yrs)", 10, 60, 28)
weight = st.sidebar.number_input("Weight (Kg)", 30, 150, 75)
height = st.sidebar.number_input("Height (cm)", 100, 200, 152)
bmi = weight / ((height/100)**2)
st.sidebar.info(f"Calculated BMI: {bmi:.1f}")

cycle_len = st.sidebar.slider("Cycle Length (days)", 20, 60, 45)
cycle_type = st.sidebar.selectbox("Cycle Regularity", ["Irregular", "Regular"])
cycle_val = 2 if cycle_type == "Irregular" else 4

amh_val = st.sidebar.number_input("AMH Level (ng/mL)", 0.0, 25.0, 15.0)

st.sidebar.markdown("---")
follicle_R = st.sidebar.slider("Follicle No. (Right)", 0, 30, 18)
follicle_L = st.sidebar.slider("Follicle No. (Left)", 0, 30, 16)

# --- MAIN AREA: IMAGE UPLOAD ---
st.subheader("🖼️ Ultrasound Scan Analysis")
uploaded_file = st.file_uploader("Upload ovarian ultrasound image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    col_img, col_res = st.columns([1, 1])
    
    with col_img:
        img_display = Image.open(uploaded_file)
        st.image(img_display, caption="Uploaded Scan", use_container_width=True)
    
    if st.button("🧠 Generate Hybrid Diagnosis", type="primary", use_container_width=True):
        with st.spinner("Executing Fusion Algorithm..."):
            
            # 1. Prepare Clinical Data (Keyword Matching Logic)
            expected_columns = rf_model.feature_names_in_
            patient_df = pd.DataFrame(np.zeros((1, len(expected_columns))), columns=expected_columns)
            
            for col in expected_columns:
                if 'Age' in col: patient_df[col] = age
                elif 'Weight' in col and 'gain' not in col: patient_df[col] = weight
                elif 'Height' in col: patient_df[col] = height
                elif 'BMI' in col: patient_df[col] = bmi
                elif 'Cycle length' in col: patient_df[col] = cycle_len
                elif 'Cycle(R/I)' in col: patient_df[col] = cycle_val
                elif 'Follicle No. (R)' in col: patient_df[col] = follicle_R
                elif 'Follicle No. (L)' in col: patient_df[col] = follicle_L
                elif 'AMH' in col: patient_df[col] = amh_val
                # Flag common symptoms as "Yes" for a high-risk test
                elif any(x in col for x in ['Weight gain', 'hair growth', 'Skin darkening', 'Pimples']):
                    patient_df[col] = 1
            
            clinical_prob = rf_model.predict_proba(patient_df)[0][1]
            
            # 2. Prepare Image Data
            img = img_display.resize((224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array /= 255.0
            image_prob = cnn_model.predict(img_array, verbose=0)[0][0]
            
            # 3. Aggressive Fusion Logic (10/90 weight split to match Jupyter)
            final_hybrid_score = (0.10 * clinical_prob) + (0.90 * image_prob)
            
            with col_res:
                st.subheader("📊 Results")
                st.metric("Clinical Confidence (RF)", f"{clinical_prob*100:.1f}%")
                st.metric("Imaging Confidence (CNN)", f"{image_prob*100:.1f}%")
                st.markdown("---")
                st.metric("HYBRID FUSION SCORE", f"{final_hybrid_score*100:.2f}%")
                
                if final_hybrid_score >= 0.50:
                    st.error("⚠️ **FINAL VERDICT: PCOS Detected (High Risk)**")
                else:
                    st.success("✅ **FINAL VERDICT: Healthy (No PCOS Detected)**")

st.markdown("---")
st.caption("Note: This tool is for research purposes and provides a probabilistic assessment based on fused data.")