
import streamlit as st
import pandas as pd
import joblib

# Step 1: Configure Streamlit page
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide"
)

# Step 2: Load trained model and features
@st.cache_resource
def load_model():
    model = joblib.load("models/diabetes_model.pkl")
    features = joblib.load("models/diabetes_features.pkl")
    return model, features

model, features = load_model()

# Step 3: Application heading
st.title("🩺 Diabetes Prediction System")
st.write(
    "Enter the required information to generate "
    "an educational machine learning prediction."
)

st.divider()

# Step 4: Create patient input form
st.subheader("Patient Information")

with st.form("diabetes_form"):

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input(
            "Number of Pregnancies",
            min_value=0,
            max_value=20,
            value=2
        )

        glucose = st.number_input(
            "Glucose Level",
            min_value=0.0,
            value=120.0
        )

        blood_pressure = st.number_input(
            "Blood Pressure",
            min_value=0.0,
            value=70.0
        )

        skin_thickness = st.number_input(
            "Skin Thickness",
            min_value=0.0,
            value=25.0
        )

    with col2:
        insulin = st.number_input(
            "Insulin Level",
            min_value=0.0,
            value=80.0
        )

        bmi = st.number_input(
            "BMI",
            min_value=0.0,
            value=28.0
        )

        diabetes_pedigree = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            value=0.5
        )

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=30
        )

    submitted = st.form_submit_button(
        "Predict Diabetes"
    )

# Step 5: Make prediction
if submitted:

    patient_data = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": diabetes_pedigree,
        "Age": age
    }

    input_df = pd.DataFrame(
        [patient_data]
    )

    input_df = input_df[features]

    # Step 6: Display prediction
    prediction = model.predict(input_df)[0]

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(
            "The model predicted the positive class (1)."
        )
    else:
        st.success(
            "The model predicted the negative class (0)."
        )

    st.warning(
        "Educational demonstration only. "
        "This result is not a medical diagnosis. "
        "Consult a qualified healthcare professional."
    )

# Step 7: Footer
st.divider()

st.caption(
    "Smart Multi-Disease Prediction System | "
    "MCA Data Science Project"
)
