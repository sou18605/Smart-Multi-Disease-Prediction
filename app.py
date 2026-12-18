
import streamlit as st
import pandas as pd
import joblib

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="MediPredict AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. LOAD MODEL
# =====================================================

@st.cache_resource
def load_diabetes_model():
    return joblib.load("models/diabetes_model.pkl")


# =====================================================
# 3. PROFESSIONAL UI DESIGN
# =====================================================

st.markdown("""
<style>

/* GLOBAL */
.stApp {
    background: #080d1a;
    color: #f1f5f9;
}

.block-container {
    max-width: 1400px;
    padding: 2.5rem 3rem 3rem 3rem;
}

h1, h2, h3, h4 {
    color: #f8fafc !important;
    font-weight: 750 !important;
}

p {
    color: #aab7ce;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111a30, #0d1528);
    border-right: 1px solid #263451;
}

section[data-testid="stSidebar"] .block-container {
    padding: 2rem 1.2rem;
}

.brand {
    font-size: 25px;
    font-weight: 850;
    color: #ffffff;
}

.brand-sub {
    font-size: 10px;
    letter-spacing: 2px;
    color: #8798b8;
    margin-top: 5px;
}

.sidebar-line {
    border-bottom: 1px solid #293750;
    margin: 25px 0;
}

/* HERO */
.hero {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(circle at 90% 10%, rgba(124, 58, 237, .30), transparent 35%),
        linear-gradient(120deg, #17264a, #121a35 65%, #20204b);
    border: 1px solid #34446b;
    border-radius: 22px;
    padding: 35px;
    margin-bottom: 30px;
    box-shadow: 0 15px 45px rgba(0,0,0,.25);
}

.hero-tag {
    color: #c4b5fd;
    background: rgba(139,92,246,.14);
    border: 1px solid rgba(167,139,250,.3);
    display: inline-block;
    border-radius: 30px;
    padding: 7px 13px;
    font-size: 11px;
    letter-spacing: 1px;
    font-weight: 700;
}

.hero h1 {
    font-size: 36px;
    margin-top: 17px;
    margin-bottom: 8px;
}

.hero p {
    font-size: 14px;
    max-width: 700px;
    line-height: 1.8;
}

/* PAGE HEADER */
.page-heading {
    font-size: 29px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 5px;
}

.page-subheading {
    font-size: 14px;
    color: #94a3b8;
    margin-bottom: 25px;
}

/* SECTION HEADER */
.section-title {
    color: #f1f5f9;
    font-size: 19px;
    font-weight: 750;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #8796b2;
    font-size: 13px;
    margin-bottom: 20px;
}

/* FORM CONTAINER */
div[data-testid="stForm"] {
    background: linear-gradient(145deg, #131f37, #101a2e);
    border: 1px solid #304365;
    border-radius: 18px;
    padding: 25px 25px 20px 25px;
    box-shadow: 0 12px 35px rgba(0,0,0,.20);
}

/* INPUT LABELS */
div[data-testid="stNumberInput"] label,
div[data-testid="stTextInput"] label,
div[data-testid="stSelectbox"] label {
    color: #dce5f5 !important;
    font-size: 13px !important;
    font-weight: 600 !important;
}

/* INPUT BOXES */
div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"] input {
    background: #1b2944 !important;
    color: #ffffff !important;
    border: 1px solid #344766 !important;
    border-radius: 9px !important;
    min-height: 43px;
}

div[data-testid="stNumberInput"] input:focus,
div[data-testid="stTextInput"] input:focus {
    border: 1px solid #8b5cf6 !important;
    box-shadow: 0 0 0 2px rgba(139,92,246,.15) !important;
}

/* FORM SUBMIT BUTTON */
div[data-testid="stFormSubmitButton"] button {
    width: 100%;
    height: 49px;
    border: none;
    border-radius: 10px;
    background: linear-gradient(100deg, #7047e8, #3978e8);
    color: white !important;
    font-size: 15px;
    font-weight: 750;
    transition: .25s;
    margin-top: 12px;
}

div[data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(100deg, #865ef4, #5594fa);
    transform: translateY(-2px);
}

/* RESULT CARDS */
.result-card {
    border-radius: 17px;
    padding: 24px;
    margin-top: 18px;
    border: 1px solid;
}

.result-positive {
    background: linear-gradient(120deg, #3a1d32, #271b31);
    border-color: #a34a70;
}

.result-negative {
    background: linear-gradient(120deg, #123b36, #142e36);
    border-color: #248b77;
}

.result-label {
    font-size: 12px;
    letter-spacing: 1.2px;
    font-weight: 700;
    color: #cbd5e1;
    text-transform: uppercase;
}

.result-value {
    font-size: 25px;
    font-weight: 850;
    color: #ffffff;
    margin-top: 10px;
}

.result-description {
    color: #c1cbdc;
    font-size: 13px;
    margin-top: 8px;
    line-height: 1.7;
}

/* INFO PANEL */
.info-panel {
    background: #151f34;
    border: 1px solid #2b3c5a;
    border-radius: 13px;
    padding: 18px;
    margin-top: 20px;
}

.info-panel p {
    font-size: 12px;
    margin-bottom: 0;
    line-height: 1.7;
}

/* METRICS */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #192744, #131e34);
    border: 1px solid #30415f;
    border-radius: 15px;
    padding: 20px;
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {
    color: #aab7ce !important;
}

div[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-weight: 800;
}

/* DISEASE CARDS */
.disease-card {
    background: linear-gradient(145deg, #192744, #121e34);
    border: 1px solid #30415f;
    border-radius: 17px;
    padding: 23px;
    margin-bottom: 16px;
    min-height: 190px;
    transition: .2s;
}

.disease-card:hover {
    border-color: #8b5cf6;
    transform: translateY(-3px);
}

.disease-icon {
    font-size: 28px;
    margin-bottom: 13px;
}

.disease-card h3 {
    font-size: 18px;
}

.disease-card p {
    font-size: 13px;
    line-height: 1.7;
}

/* GENERAL BUTTON */
.stButton > button {
    background: linear-gradient(100deg, #7047e8, #3978e8);
    color: white !important;
    border: none;
    border-radius: 9px;
}

/* DIVIDER */
hr {
    border-color: #283852;
}

/* FOOTER */
.footer {
    text-align: center;
    color: #72819c;
    font-size: 12px;
    padding: 25px;
    margin-top: 35px;
    border-top: 1px solid #263451;
}

/* HIDE DEFAULT FOOTER */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("""
    <div class="brand">🏥 MediPredict AI</div>
    <div class="brand-sub">HEALTHCARE INTELLIGENCE</div>
    <div class="sidebar-line"></div>
    """, unsafe_allow_html=True)

    st.markdown("### Navigation")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Diabetes Prediction",
            "Kidney Disease Prediction",
            "Liver Disease Prediction",
            "Heart Disease Prediction",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.markdown('<div class="sidebar-line"></div>',
                unsafe_allow_html=True)

    st.caption("APPLICATION VERSION")
    st.write("Version 1.0.0")

    st.caption("POWERED BY")
    st.write("Python · Machine Learning · Streamlit")


# =====================================================
# 5. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">✦ AI POWERED HEALTHCARE PLATFORM</div>
        <h1>Smart Multi-Disease<br>Prediction System</h1>
        <p>
            Explore an intelligent machine learning platform
            designed to demonstrate prediction across four
            major disease categories.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Platform Overview</div>',
                unsafe_allow_html=True)

    st.markdown(
        '<div class="section-subtitle">Your healthcare intelligence platform at a glance.</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Disease Modules", "04")
    c2.metric("ML Models", "04")
    c3.metric("Platform", "Python")
    c4.metric("Interface", "Streamlit")

    st.markdown('<br>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Prediction Modules</div>',
                unsafe_allow_html=True)

    st.markdown(
        '<div class="section-subtitle">Explore the available disease prediction modules.</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="disease-card">
            <div class="disease-icon">🩸</div>
            <h3>Diabetes Prediction</h3>
            <p>Machine learning analysis using glucose, BMI, age
            and other health parameters.</p>
        </div>

        <div class="disease-card">
            <div class="disease-icon">🫘</div>
            <h3>Kidney Disease Prediction</h3>
            <p>Analysis of kidney-related health parameters.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="disease-card">
            <div class="disease-icon">❤️</div>
            <h3>Heart Disease Prediction</h3>
            <p>Machine learning analysis of cardiovascular
            health parameters.</p>
        </div>

        <div class="disease-card">
            <div class="disease-icon">🧬</div>
            <h3>Liver Disease Prediction</h3>
            <p>Analysis of liver-related health parameters.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-panel">
        <h3>⚕️ Medical Disclaimer</h3>
        <p>This application is an academic project. Its predictions
        are experimental and must not be used as a medical diagnosis
        or for treatment decisions.</p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 6. DIABETES PREDICTION
# =====================================================

elif page == "Diabetes Prediction":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">🩸 METABOLIC HEALTH ANALYSIS</div>
        <h1>Diabetes Prediction</h1>
        <p>
            Enter the patient parameters below to generate
            a machine learning-based prediction.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Patient Information</div>',
                unsafe_allow_html=True)

    st.markdown(
        '<div class="section-subtitle">Complete all eight fields to perform the prediction.</div>',
        unsafe_allow_html=True
    )

    try:

        model = load_diabetes_model()

        with st.form("diabetes_prediction_form"):

            st.markdown("#### Personal & Medical Parameters")

            col1, col2 = st.columns(2, gap="large")

            with col1:

                pregnancies = st.number_input(
                    "Pregnancies",
                    min_value=0,
                    max_value=20,
                    value=1,
                    help="Number of previous pregnancies."
                )

                glucose = st.number_input(
                    "Glucose Level (mg/dL)",
                    min_value=0.0,
                    max_value=300.0,
                    value=120.0
                )

                blood_pressure = st.number_input(
                    "Blood Pressure (mm Hg)",
                    min_value=0.0,
                    max_value=200.0,
                    value=70.0
                )

                skin_thickness = st.number_input(
                    "Skin Thickness (mm)",
                    min_value=0.0,
                    max_value=100.0,
                    value=20.0
                )

            with col2:

                insulin = st.number_input(
                    "Insulin Level (mu U/ml)",
                    min_value=0.0,
                    max_value=1000.0,
                    value=80.0
                )

                bmi = st.number_input(
                    "BMI",
                    min_value=0.0,
                    max_value=100.0,
                    value=25.0
                )

                diabetes_pedigree = st.number_input(
                    "Diabetes Pedigree Function",
                    min_value=0.0,
                    max_value=3.0,
                    value=0.5
                )

                age = st.number_input(
                    "Age (years)",
                    min_value=1,
                    max_value=120,
                    value=30
                )

            st.markdown("<br>", unsafe_allow_html=True)

            submitted = st.form_submit_button(
                "🔍  ANALYZE & PREDICT",
                use_container_width=True
            )

        if submitted:

            input_data = pd.DataFrame([{
                "Pregnancies": pregnancies,
                "Glucose": glucose,
                "BloodPressure": blood_pressure,
                "SkinThickness": skin_thickness,
                "Insulin": insulin,
                "BMI": bmi,
                "DiabetesPedigreeFunction": diabetes_pedigree,
                "Age": age
            }])

            zero_columns = [
                "Glucose",
                "BloodPressure",
                "SkinThickness",
                "Insulin",
                "BMI"
            ]

            input_data[zero_columns] = input_data[
                zero_columns
            ].replace(0, float("nan"))

            prediction = model.predict(input_data)[0]

            st.markdown("---")

            st.markdown(
                '<div class="section-title">Analysis Result</div>',
                unsafe_allow_html=True
            )

            if prediction == 1:

                st.markdown("""
                <div class="result-card result-positive">
                    <div class="result-label">MODEL PREDICTION</div>
                    <div class="result-value">⚠️ Diabetes Detected</div>
                    <div class="result-description">
                        The machine learning model classified this
                        input as belonging to the diabetes-positive
                        category. This is not a confirmed diagnosis.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown("""
                <div class="result-card result-negative">
                    <div class="result-label">MODEL PREDICTION</div>
                    <div class="result-value">✓ No Diabetes Detected</div>
                    <div class="result-description">
                        The machine learning model classified this
                        input as belonging to the diabetes-negative
                        category. This does not rule out diabetes.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("""
            <div class="info-panel">
                <p>
                    <b>Important:</b> This result is an experimental
                    machine learning output for educational purposes.
                    It is not a medical diagnosis. Consult a qualified
                    healthcare professional for medical evaluation.
                </p>
            </div>
            """, unsafe_allow_html=True)

    except FileNotFoundError:

        st.error("Diabetes model not found. Check models/diabetes_model.pkl.")

    except Exception as e:

        st.error(f"Prediction error: {e}")


# =====================================================
# 7. KIDNEY DISEASE
# =====================================================

elif page == "Kidney Disease Prediction":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">🫘 RENAL HEALTH ANALYSIS</div>
        <h1>Kidney Disease Prediction</h1>
        <p>Kidney disease prediction module.</p>
    </div>
    """, unsafe_allow_html=True)

    st.info("Kidney prediction form will be integrated next.")


# =====================================================
# 8. LIVER DISEASE
# =====================================================

elif page == "Liver Disease Prediction":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">🧬 LIVER HEALTH ANALYSIS</div>
        <h1>Liver Disease Prediction</h1>
        <p>Liver disease prediction module.</p>
    </div>
    """, unsafe_allow_html=True)

    st.info("Liver prediction form will be integrated next.")


# =====================================================
# 9. HEART DISEASE
# =====================================================

elif page == "Heart Disease Prediction":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">❤️ CARDIOVASCULAR ANALYSIS</div>
        <h1>Heart Disease Prediction</h1>
        <p>Heart disease prediction module.</p>
    </div>
    """, unsafe_allow_html=True)

    st.info("Heart prediction form will be integrated next.")


# =====================================================
# 10. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">ABOUT THE PLATFORM</div>
        <h1>About MediPredict AI</h1>
        <p>
            An academic machine learning project exploring
            healthcare data analysis and disease prediction.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Description")

    st.write("""
    Smart Multi-Disease Prediction System is a Python-based
    machine learning project developed to demonstrate the use
    of classification algorithms on healthcare datasets.
    """)

    st.subheader("Technology Stack")

    col1, col2, col3 = st.columns(3)

    col1.markdown('<div class="disease-card">🐍 Python</div>',
                  unsafe_allow_html=True)
    col2.markdown('<div class="disease-card">📊 Pandas & NumPy</div>',
                  unsafe_allow_html=True)
    col3.markdown('<div class="disease-card">🤖 Scikit-learn</div>',
                  unsafe_allow_html=True)

    col1.markdown('<div class="disease-card">📈 Matplotlib</div>',
                  unsafe_allow_html=True)
    col2.markdown('<div class="disease-card">🌐 Streamlit</div>',
                  unsafe_allow_html=True)
    col3.markdown('<div class="disease-card">🗃️ Joblib</div>',
                  unsafe_allow_html=True)

    st.subheader("Machine Learning Algorithms")

    st.write("""
    - Logistic Regression
    - Random Forest Classifier
    """)


# =====================================================
# 11. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    <b>MediPredict AI</b><br>
    Smart Multi-Disease Prediction System<br>
    Healthcare Intelligence Platform<br><br>
    Academic Project · Version 1.0.0
</div>
""", unsafe_allow_html=True)
