import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import base64

# ===============================
# Page Config
# ===============================
st.set_page_config(
    page_title="🌱 Smart Agro Recommender",
    layout="wide",
    page_icon="🌾"
)

st.markdown("<h1 style='text-align: center; color: green;'>🌾 Smart Agro Recommender System</h1>", unsafe_allow_html=True)

# ===============================
# Check Ollama
# ===============================
try:
    import ollama
    ollama_available = True
except ImportError:
    ollama_available = False
    st.warning("⚠️ Ollama module not found. AI recommendations will be disabled.")

# ===============================
# Load Model
# ===============================
@st.cache_resource
def load_model():
    try:
        model = pickle.load(open("models/crop_model.pkl", "rb"))
        le = pickle.load(open("models/label_encoder.pkl", "rb"))
        scaler = pickle.load(open("models/scaler.pkl", "rb"))
        return model, le, scaler
    except Exception as e:
        st.error("⚠️ Model files not found! Please run the training script first.")
        return None, None, None

model, le, scaler = load_model()

# ===============================
# Sidebar Navigation
# ===============================
page = st.sidebar.radio(
    "📂 Navigation",
    ["🌿 Crop & AI Recommendation", "📜 History", "📚 Cultivation Guide"]
)

# ===============================
# Crop & AI Recommendation
# ===============================
if page == "🌿 Crop & AI Recommendation":
    st.subheader("Enter Soil and Climate Parameters")

    # Input Cards
    with st.container():
        st.markdown("### ⚡ Nutrients")
        col1, col2, col3 = st.columns(3)
        with col1:
            N = st.number_input("Nitrogen (N)", min_value=0.0, max_value=150.0, value=50.0)
        with col2:
            P = st.number_input("Phosphorus (P)", min_value=0.0, max_value=150.0, value=50.0)
        with col3:
            K = st.number_input("Potassium (K)", min_value=0.0, max_value=150.0, value=50.0)

    with st.container():
        st.markdown("### 🌡 Climate & Soil")
        col1, col2, col3 = st.columns(3)
        with col1:
            temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=25.0)
        with col2:
            humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=80.0)
        with col3:
            ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5)
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=200.0)

    st.markdown("---")
    if st.button("🌱 Recommend Crop & AI Advice"):
        if model:
            features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
            features_scaled = scaler.transform(features)
            pred_encoded = model.predict(features_scaled)[0]
            crop_name = le.inverse_transform([pred_encoded])[0]

            st.markdown(f"<h2 style='text-align:center; color: darkgreen;'>✅ Recommended Crop: {crop_name.upper()}</h2>", unsafe_allow_html=True)

            # Save history
            hist_data = {
                "Timestamp": [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
                "N": [N], "P": [P], "K": [K],
                "Temperature": [temperature],
                "Humidity": [humidity],
                "pH": [ph],
                "Rainfall": [rainfall],
                "Recommended Crop": [crop_name]
            }
            if os.path.exists("history.csv"):
                old_hist = pd.read_csv("history.csv")
                new_hist = pd.concat([old_hist, pd.DataFrame(hist_data)], ignore_index=True)
            else:
                new_hist = pd.DataFrame(hist_data)
            new_hist.to_csv("history.csv", index=False)
            st.info("💾 Prediction saved to history.")

            # AI Recommendation
            if ollama_available:
                ai_prompt = f"Give the crop recommendation for {crop_name}, including maintenance tips and cultivation techniques in a modern formatted manner."
                try:
                    response = ollama.chat(
                        model="Jayasimma/Puzhavan",
                        messages=[{"role": "user", "content": ai_prompt}],
                        stream=False
                    )
                    ai_message = response["message"]["content"]
                    st.markdown(f"<div style='padding:15px; border:2px solid #4CAF50; border-radius:10px; background-color:#F0FFF0;'><h3>🤖 AI Recommendation</h3>{ai_message}</div>", unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"⚠️ Failed to fetch AI recommendation: {e}")
            else:
                st.warning("⚠️ Ollama not available. AI recommendation skipped.")

# ===============================
# History Page
# ===============================
elif page == "📜 History":
    st.subheader("📜 Crop Recommendation History")
    if os.path.exists("history.csv"):
        df = pd.read_csv("history.csv")
        st.dataframe(df.style.set_properties(**{'background-color': '#f0f0f0','color':'black','border-color':'white'}))
    else:
        st.info("No history found yet. Run a crop recommendation first!")

# ===============================
# Cultivation Guide Page
# ===============================
elif page == "📚 Cultivation Guide":
    st.subheader("📚 Crop Cultivation Guide")

    pdf_files = [f for f in os.listdir() if f.endswith(".pdf")]

    if pdf_files:
        selected_pdf = st.selectbox("Select a PDF file", pdf_files)
        pdf_path = os.path.abspath(selected_pdf)
        st.markdown(f"📖 Showing: **{selected_pdf}**")
        st.download_button("📥 Download PDF", open(pdf_path, "rb"), file_name=selected_pdf)

        with open(pdf_path, "rb") as f:
            base64_pdf = base64.b64encode(f.read()).decode('utf-8')
            pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="800px"></iframe>'
            st.markdown(pdf_display, unsafe_allow_html=True)
    else:
        st.warning("⚠️ No PDF cultivation guides found in this folder.")
