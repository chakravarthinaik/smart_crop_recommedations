import streamlit as st
import pandas as pd
import joblib
import google.generativeai as genai
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import os

# ---------------------------------------------------
# Load GEMINI API KEY
# ---------------------------------------------------
load_dotenv()
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=GEMINI_KEY)

# ---------------------------------------------------
# Streamlit Page Config
# ---------------------------------------------------
st.set_page_config(page_title="🌾 Smart Crop ML + Gemini", layout="centered")
st.title("🌱 Smart Crop Recommendation System")
st.write("Train ML model + Predict crops + Use Gemini for explanations")

# ---------------------------------------------------
# UPLOAD CSV
# ---------------------------------------------------
st.header("📁 Upload Crop Dataset (CSV)")
uploaded_file = st.file_uploader("Upload Crop_recommendation.csv", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.success("✅ Dataset uploaded successfully!")
    st.write(data.head())

    # ---------------------------------------------------
    # TRAIN MODEL BUTTON
    # ---------------------------------------------------
    if st.button("✅ Train Machine Learning Model"):
        try:
            X = data.drop("label", axis=1)
            y = data["label"]

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            

            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)

            joblib.dump(model, "crop_model.pkl")

            st.success("🎉 Model trained and saved as crop_model.pkl!")

        except Exception as e:
            st.error(f"❌ Error training model: {e}")

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------
st.header("📦 Load Trained Model")

if os.path.exists("crop_model.pkl"):
    model = joblib.load("crop_model.pkl")
    st.success("✅ Model loaded successfully!")
else:
    st.warning("⚠️ Train the model first or upload crop_model.pkl")
    model = None

# ---------------------------------------------------
# PREDICTION UI
# ---------------------------------------------------
if model:
    st.header("🌾 Predict Best Crop")

    N = st.number_input("🧪 Nitrogen (N)", 0, 200, 50)
    P = st.number_input("🧪 Phosphorus (P)", 0, 200, 50)
    K = st.number_input("🧪 Potassium (K)", 0, 200, 50)
    temperature = st.number_input("🌡 Temperature (°C)", 0.0, 60.0, 25.0)
    humidity = st.number_input("💧 Humidity (%)", 0.0, 100.0, 60.0)
    ph = st.number_input("⚗️ Soil pH", 0.0, 14.0, 6.5)
    rainfall = st.number_input("🌧 Rainfall (mm)", 0.0, 300.0, 100.0)

    if st.button("🌱 Recommend Crop"):
        sample = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
                              columns=['N','P','K','temperature','humidity','ph','rainfall'])

        predicted_crop = model.predict(sample)[0]
        proba = model.predict_proba(sample)[0]

        top3_idx = proba.argsort()[-3:][::-1]
        top3_crops = [(model.classes_[i], round(proba[i]*100, 2)) for i in top3_idx]

        st.success(f"🌾 **Recommended Crop: {predicted_crop}**")

        st.subheader("📊 Top 3 Crops (Probability)")
        st.bar_chart({crop: prob for crop, prob in top3_crops})

        # ---------------------------------------------------
        # GEMINI EXPLANATION
        # ---------------------------------------------------
        st.subheader("🤖 Gemini AI Explanation")

        prompt = f"""
        Soil & Weather:
        - N: {N}, P: {P}, K: {K}
        - Temp: {temperature}°C, Humidity: {humidity}%
        - pH: {ph}, Rainfall: {rainfall}mm
        
        ML recommends: {predicted_crop}

        Explain WHY this crop is suitable,
        AND give 3 simple care tips.
        """

        try:
            gemini_model = genai.GenerativeModel("gemini-2.0-flash")
            response = gemini_model.generate_content(prompt)
            st.write(response.text)
        except Exception as e:
            st.error(f"❌ Gemini error: {e}")
