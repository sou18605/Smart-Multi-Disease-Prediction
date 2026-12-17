
import streamlit as st
import pandas as pd
import joblib

# Step 1: Load trained model
@st.cache_resource
def load_model():
    return joblib.load("models/heart_model.pkl")

model = load_model()

# Step 2: Page configuration
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# Step 3: Application heading
st.title("❤️ Heart Disease Prediction System")

st.write(
    "Enter the required information to get an educational "
    "machine learning prediction."
)

st.divider()

# Step 4: Create input form
with st.form("heart_prediction_form"):

    st.subheader("Patient Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 1, 120, 45)

        sex = st.selectbox(
            "Sex",
            [0, 1],
            format_func=lambda x: "Female" if x == 0 else "Male"
        )

        cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])

        trestbps = st.number_input(
            "Resting Blood Pressure", 50.0, 250.0, 130.0
        )

        chol = st.number_input(
            "Cholesterol Level", 50.0, 600.0, 230.0
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        restecg = st.selectbox("Resting ECG Result", [0, 1, 2])

    with col2:
        thalach = st.number_input(
            "Maximum Heart Rate", 50.0, 250.0, 150.0
        )

        exang = st.selectbox(
            "Exercise Induced Angina",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        oldpeak = st.number_input(
            "ST Depression", 0.0, 10.0, 1.0
        )

        slope = st.selectbox("Slope", [0, 1, 2])

        ca = st.selectbox("Number of Major Vessels", [0, 1, 2, 3, 4])

        thal = st.selectbox("Thalassemia Value", [0, 1, 2, 3])

    submitted = st.form_submit_button(
        "Predict Heart Disease",
        use_container_width=True
    )

# Step 5: Make prediction
if submitted:

    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    prediction = model.predict(input_data)[0]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("The model predicts: Heart Disease Detected")
    else:
        st.success("The model predicts: No Heart Disease Detected")

    st.warning(
        "This is an educational machine learning prediction, "
        "not a medical diagnosis. Consult a qualified healthcare "
        "professional for medical evaluation."
    )

st.divider()

st.caption("Smart Multi-Disease Prediction System | Heart Disease Module")
