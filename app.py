import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_csv("Property.csv")

# Features and target
X = df.drop('TARGET(PRICE_IN_LACS)', axis=1)
y = df['TARGET(PRICE_IN_LACS)']

# Feature lists
categorical_features = [
    'POSTED_BY',
    'BHK_OR_RK',
    'ADDRESS'
]

numerical_features = [
    'UNDER_CONSTRUCTION',
    'RERA',
    'BHK_NO.',
    'SQUARE_FT',
    'READY_TO_MOVE',
    'RESALE',
    'LONGITUDE',
    'LATITUDE'
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            'cat',
            OneHotEncoder(handle_unknown='ignore'),
            categorical_features
        ),
        (
            'num',
            'passthrough',
            numerical_features
        )
    ]
)

# Model
model = Pipeline([
    ('preprocessor', preprocessor),
    ('model', RandomForestRegressor(
        n_estimators=20,
        max_depth=10,
        random_state=42
    ))
])

# Train model
model.fit(X, y)

# Streamlit UI
st.title("🏠 House Price Prediction System")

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
    "Bangalore"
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

    st.success(f"Predicted House Price: ₹ {prediction[0]:.2f} Lakhs")
    
