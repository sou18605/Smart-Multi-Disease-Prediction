
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# STEP 1: PAGE CONFIGURATION
st.set_page_config(
    page_title="Kidney Disease Prediction",
    page_icon="🩺",
    layout="wide"
)

# STEP 2: LOAD TRAINED MODEL
@st.cache_resource
def load_model():
    return joblib.load("models/kidney_model_tuned.pkl")

model = load_model()

# STEP 3: APPLICATION TITLE
st.title("🩺 Kidney Disease Prediction System")

st.write(
    "Enter the required information to obtain an "
    "educational machine-learning prediction."
)

st.warning(
    "This application is for educational purposes only. "
    "It cannot diagnose kidney disease."
)

st.divider()

# STEP 4: CREATE INPUT FORM
with st.form("kidney_prediction_form"):

    st.subheader("Numerical Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=0.0, max_value=120.0, value=50.0)
        bp = st.number_input("Blood Pressure", min_value=0.0, value=80.0)
        sg = st.number_input("Specific Gravity", min_value=0.0, value=1.020, format="%.3f")
        al = st.number_input("Albumin", min_value=0.0, value=0.0)
        su = st.number_input("Sugar", min_value=0.0, value=0.0)

    with col2:
        bgr = st.number_input("Blood Glucose Random", min_value=0.0, value=120.0)
        bu = st.number_input("Blood Urea", min_value=0.0, value=30.0)
        sc = st.number_input("Serum Creatinine", min_value=0.0, value=1.0)
        sod = st.number_input("Sodium", min_value=0.0, value=135.0)
        pot = st.number_input("Potassium", min_value=0.0, value=4.5)

    with col3:
        hemo = st.number_input("Hemoglobin", min_value=0.0, value=15.0)
        pcv = st.number_input("Packed Cell Volume", min_value=0.0, value=45.0)
        wc = st.number_input("White Blood Cell Count", min_value=0.0, value=8000.0)
        rc = st.number_input("Red Blood Cell Count", min_value=0.0, value=5.0)

    st.divider()

    st.subheader("Categorical Details")

    col4, col5 = st.columns(2)

    with col4:
        rbc = st.selectbox("Red Blood Cells", ["normal", "abnormal"])
        pc = st.selectbox("Pus Cell", ["normal", "abnormal"])
        pcc = st.selectbox("Pus Cell Clumps", ["notpresent", "present"])
        ba = st.selectbox("Bacteria", ["notpresent", "present"])
        htn = st.selectbox("Hypertension", ["no", "yes"])

    with col5:
        dm = st.selectbox("Diabetes Mellitus", ["no", "yes"])
        cad = st.selectbox("Coronary Artery Disease", ["no", "yes"])
        appet = st.selectbox("Appetite", ["good", "poor"])
        pe = st.selectbox("Pedal Edema", ["no", "yes"])
        ane = st.selectbox("Anemia", ["no", "yes"])

    st.divider()

    submit = st.form_submit_button(
        "Predict Kidney Disease",
        use_container_width=True
    )

# STEP 5: MAKE PREDICTION
if submit:

    patient_data = {
        "age": age,
        "bp": bp,
        "sg": sg,
        "al": al,
        "su": su,
        "rbc": rbc,
        "pc": pc,
        "pcc": pcc,
        "ba": ba,
        "bgr": bgr,
        "bu": bu,
        "sc": sc,
        "sod": sod,
        "pot": pot,
        "hemo": hemo,
        "pcv": pcv,
        "wc": wc,
        "rc": rc,
        "htn": htn,
        "dm": dm,
        "cad": cad,
        "appet": appet,
        "pe": pe,
        "ane": ane
    }

    input_df = pd.DataFrame([patient_data])

    feature_order = [
        "age", "bp", "sg", "al", "su",
        "rbc", "pc", "pcc", "ba",
        "bgr", "bu", "sc", "sod", "pot",
        "hemo", "pcv", "wc", "rc",
        "htn", "dm", "cad", "appet", "pe", "ane"
    ]

    input_df = input_df[feature_order]

    prediction = model.predict(input_df)[0]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Model classification: CKD")
        st.write(
            "The model classified the entered information "
            "as belonging to the CKD category."
        )
    else:
        st.success("Model classification: NOT CKD")
        st.write(
            "The model classified the entered information "
            "as belonging to the NOT CKD category."
        )

    st.info(
        "This result is not a medical diagnosis. "
        "Please consult a qualified healthcare professional."
    )
