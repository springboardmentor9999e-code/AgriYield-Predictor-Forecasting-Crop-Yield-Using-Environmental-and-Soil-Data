import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ---------------------------
# PAGE SETTINGS
# ---------------------------

st.set_page_config(page_title="AgriYield Predictor", layout="wide")

# ---------------------------
# COLOR THEME
# ---------------------------

st.markdown("""
<style>

.stApp {
background-color: #e8f5e9;
}

.header {
background-color: #2e7d32;
padding:20px;
border-radius:10px;
color:white;
text-align:center;
}

.card {
background-color:white;
padding:20px;
border-radius:10px;
box-shadow:2px 2px 10px rgba(0,0,0,0.1);
}

.stButton>button {
background-color:#2e7d32;
color:white;
font-size:18px;
border-radius:10px;
padding:10px 25px;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------
# LOAD MODEL
# ---------------------------
model = joblib.load("../Model/crop_yield_random_forest_model.pkl")

# ---------------------------
# HEADER
# ---------------------------

st.markdown("""
<div class="header">
<h1>🌾 AgriYield Crop Yield Predictor</h1>
<p>AI system to estimate crop yield using weather and soil data</p>
</div>
""", unsafe_allow_html=True)

st.write("")

# ---------------------------
# CROP SECTION (FIRST)
# ---------------------------

st.markdown("<div class='card'>", unsafe_allow_html=True)

st.subheader("🌾 Crop Information")

col7, col8 = st.columns(2)

with col7:
    crop = st.selectbox(
        "Select Crop",
        ["Rice","Wheat","Maize","Sugarcane","Millets","Pulses","Oilseeds","Groundnut","Jute"]
    )

with col8:
    soil_type = st.selectbox(
        "Soil Type",
        ["Loamy","Sandy","Silty","Clay"]
    )

st.subheader("🌤 Season")

season = st.selectbox(
    "Select Crop Season",
    ["Kharif", "Rabi", "Zaid"]
)

st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------
# WEATHER SECTION (SECOND)
# ---------------------------

st.write("")

st.markdown("<div class='card'>", unsafe_allow_html=True)

st.subheader("🌦 Weather Information")

col1, col2, col3 = st.columns(3)

with col1:
    year = st.number_input("Year", 2020, 2035, 2024)

with col2:
    rainfall = st.number_input("Rainfall (mm)", value=800.0)

with col3:
    temperature = st.number_input("Temperature (°C)", value=25.0)

humidity = st.number_input("Humidity (%)", value=60.0)

st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------
# SOIL SECTION (THIRD)
# ---------------------------

st.write("")

st.markdown("<div class='card'>", unsafe_allow_html=True)

st.subheader("🌱 Soil Information")

st.info("""
Typical Nutrient Ranges:

Nitrogen : 40 – 120 kg/ha  
Phosphorus : 20 – 60 kg/ha  
Potassium : 20 – 80 kg/ha
""")

# OPTION: Unknown NPK
unknown_npk = st.checkbox("I don't know NPK values")

if unknown_npk:
    st.info("Select soil fertility level, system will auto-fill NPK values")

    fertility = st.selectbox("Soil Fertility Level", ["Low", "Medium", "High"])

    if fertility == "Low":
        soil_n, soil_p, soil_k = 40.0, 20.0, 20.0
    elif fertility == "Medium":
        soil_n, soil_p, soil_k = 70.0, 40.0, 40.0
    else:
        soil_n, soil_p, soil_k = 100.0, 60.0, 60.0

    st.success(f"Auto-filled Values → N: {soil_n}, P: {soil_p}, K: {soil_k}")

else:
    col4, col5, col6 = st.columns(3)

    with col4:
        soil_n = st.number_input("Nitrogen (kg/ha)", value=50.0)

    with col5:
        soil_p = st.number_input("Phosphorus (kg/ha)", value=40.0)

    with col6:
        soil_k = st.number_input("Potassium (kg/ha)", value=40.0)
soil_ph = st.number_input("Soil pH", value=6.5)

st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------
# FEATURE ENGINEERING
# ---------------------------

Total_Nutrients = soil_n + soil_p + soil_k
NPK_Ratio = soil_n / (soil_p + soil_k + 1)

crop_Groundnut = 1 if crop=="Groundnut" else 0
crop_Jute = 1 if crop=="Jute" else 0
crop_Maize = 1 if crop=="Maize" else 0
crop_Millets = 1 if crop=="Millets" else 0
crop_Oilseeds = 1 if crop=="Oilseeds" else 0
crop_Pulses = 1 if crop=="Pulses" else 0
crop_Rice = 1 if crop=="Rice" else 0
crop_Sugarcane = 1 if crop=="Sugarcane" else 0
crop_Wheat = 1 if crop=="Wheat" else 0

Soil_Type_Loamy = 1 if soil_type=="Loamy" else 0
Soil_Type_Sandy = 1 if soil_type=="Sandy" else 0
Soil_Type_Silty = 1 if soil_type=="Silty" else 0

# ---------------------------
# PREDICTION
# ---------------------------

st.write("")

if st.button("🌾 Predict Crop Yield"):

    sample = pd.DataFrame([[

        year,
        rainfall,
        temperature,
        humidity,
        soil_n,
        soil_p,
        soil_k,
        soil_ph,
        Total_Nutrients,
        NPK_Ratio,

        crop_Groundnut,
        crop_Jute,
        crop_Maize,
        crop_Millets,
        crop_Oilseeds,
        crop_Pulses,
        crop_Rice,
        crop_Sugarcane,
        crop_Wheat,

        Soil_Type_Loamy,
        Soil_Type_Sandy,
        Soil_Type_Silty

    ]], columns=[

        'year',
        'rainfall_mm',
        'temperature_C',
        'humidity_pct',
        'soil_N_kg_ha',
        'soil_P_kg_ha',
        'soil_K_kg_ha',
        'soil_pH',
        'Total_Nutrients',
        'NPK_Ratio',

        'crop_Groundnut',
        'crop_Jute',
        'crop_Maize',
        'crop_Millets',
        'crop_Oilseeds',
        'crop_Pulses',
        'crop_Rice',
        'crop_Sugarcane',
        'crop_Wheat',

        'Soil_Type_Loamy',
        'Soil_Type_Sandy',
        'Soil_Type_Silty'
    ])

    prediction_log = model.predict(sample)

    actual_yield = np.expm1(prediction_log)

    predicted = actual_yield[0]

    st.success(f"🌾 Estimated Crop Yield: {predicted:.2f} kg/ha")

# ---------------------------
# SIMPLE FARMER SUGGESTIONS
# ---------------------------

    st.subheader("👨‍🌾 Suggestions for Better Yield")

    if rainfall < 700:
        st.write("• Provide additional irrigation for better crop growth.")

    if soil_n < 50:
        st.write("• Apply nitrogen fertilizer to improve soil fertility.")

    if soil_ph < 6:
        st.write("• Soil is acidic. Adding lime can help balance pH.")

    if humidity < 40:
        st.write("• Use mulching to retain soil moisture.")

    if season == "Kharif":
        st.write("• Kharif crops need good rainfall. Ensure proper drainage in heavy rain.")

    if season == "Rabi":
        st.write("• Rabi crops grow in cooler temperatures. Maintain proper irrigation.")

    if season == "Zaid":
        st.write("• Zaid crops grow in summer. Ensure sufficient water supply.")