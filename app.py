import streamlit as st
import joblib
import pandas as pd

# Load trained model
model = joblib.load("house_price_model.pkl")

st.title("🏠 House Price Prediction System")

st.write("Enter property details below:")

posted_by = st.selectbox(
    "Posted By",
    ["Owner", "Dealer", "Builder"]
)

under_construction = st.selectbox(
    "Under Construction",
    [0, 1]
)

rera = st.selectbox(
    "RERA Approved",
    [0, 1]
)

bhk_no = st.number_input(
    "BHK Number",
    min_value=1,
    value=2
)

bhk_or_rk = st.selectbox(
    "BHK or RK",
    ["BHK", "RK"]
)

square_ft = st.number_input(
    "Square Feet",
    min_value=100,
    value=1000
)

ready_to_move = st.selectbox(
    "Ready To Move",
    [0, 1]
)

resale = st.selectbox(
    "Resale",
    [0, 1]
)

address = st.text_input(
    "Address",
    value="Bangalore"
)

longitude = st.number_input(
    "Longitude",
    value=77.59
)

latitude = st.number_input(
    "Latitude",
    value=12.97
)

if st.button("Predict Price"):

    input_df = pd.DataFrame({
        'POSTED_BY': [posted_by],
        'UNDER_CONSTRUCTION': [under_construction],
        'RERA': [rera],
        'BHK_NO.': [bhk_no],
        'BHK_OR_RK': [bhk_or_rk],
        'SQUARE_FT': [square_ft],
        'READY_TO_MOVE': [ready_to_move],
        'RESALE': [resale],
        'ADDRESS': [address],
        'LONGITUDE': [longitude],
        'LATITUDE': [latitude]
    })

    prediction = model.predict(input_df)

    st.success(
        f"Predicted House Price: ₹ {prediction[0]:.2f} Lakhs"
    )

