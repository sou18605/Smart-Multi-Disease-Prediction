
import streamlit as st

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="MediPredict AI | Healthcare Intelligence",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM PROFESSIONAL CSS
# =====================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background: #0b1020;
    color: #f1f5f9;
    font-family: 'Inter', sans-serif;
}

/* Main content spacing */
.block-container {
    max-width: 1450px;
    padding-top: 2.5rem;
    padding-bottom: 2rem;
}

/* Main headings */
h1, h2, h3, h4 {
    color: #f8fafc !important;
    font-weight: 700 !important;
    letter-spacing: -0.5px;
}

/* Paragraphs */
p {
    color: #aab6cc;
    line-height: 1.7;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #111a30;
    border-right: 1px solid #263450;
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label {
    color: #cbd5e1 !important;
}

/* Sidebar title */
.sidebar-brand {
    font-size: 25px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 5px;
}

.sidebar-subtitle {
    color: #8796b2;
    font-size: 12px;
    letter-spacing: 1px;
    text-transform: uppercase;
}

/* Navigation radio */
div[data-testid="stRadio"] label {
    background: transparent;
    padding: 8px 10px;
    border-radius: 9px;
    transition: 0.2s;
}

/* Hero section */
.hero {
    background:
        radial-gradient(circle at 85% 20%, #4934a6 0%, transparent 35%),
        linear-gradient(120deg, #18264a, #111a35 65%, #20204b);
    padding: 42px;
    border-radius: 22px;
    border: 1px solid #39466d;
    margin-bottom: 30px;
    box-shadow: 0 15px 40px rgba(0,0,0,0.25);
}

.hero-tag {
    display: inline-block;
    background: rgba(139, 92, 246, 0.18);
    border: 1px solid rgba(167, 139, 250, 0.35);
    color: #c4b5fd;
    padding: 7px 13px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 18px;
}

.hero h1 {
    font-size: 36px;
    margin: 0;
    line-height: 1.3;
}

.hero p {
    color: #bac7df;
    font-size: 15px;
    max-width: 700px;
    margin-top: 14px;
}

/* Section heading */
.section-heading {
    font-size: 22px;
    font-weight: 750;
    color: #f8fafc;
    margin-top: 30px;
    margin-bottom: 5px;
}

.section-description {
    color: #8796b2;
    font-size: 13px;
    margin-bottom: 20px;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #192541, #151e34);
    border: 1px solid #293958;
    border-radius: 16px;
    padding: 22px;
    min-height: 115px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.16);
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {
    color: #9eacc7 !important;
    font-size: 13px !important;
}

div[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 27px !important;
    font-weight: 800 !important;
}

/* Disease cards */
.disease-card {
    background: linear-gradient(145deg, #192541, #141e33);
    border: 1px solid #2c3c5c;
    border-radius: 18px;
    padding: 25px;
    min-height: 205px;
    margin-bottom: 17px;
    transition: all 0.25s ease;
    box-shadow: 0 8px 25px rgba(0,0,0,0.13);
}

.disease-card:hover {
    border-color: #8b5cf6;
    transform: translateY(-3px);
    box-shadow: 0 12px 30px rgba(99,102,241,0.12);
}

.disease-icon {
    width: 48px;
    height: 48px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #27365a;
    border-radius: 13px;
    font-size: 25px;
    margin-bottom: 18px;
}

.disease-card h3 {
    font-size: 18px;
    margin-bottom: 9px;
}

.disease-card p {
    color: #9eacc7;
    font-size: 13px;
    margin-bottom: 15px;
}

.card-label {
    display: inline-block;
    color: #c4b5fd;
    background: rgba(139,92,246,0.12);
    border: 1px solid rgba(139,92,246,0.2);
    border-radius: 20px;
    padding: 5px 11px;
    font-size: 11px;
}

/* Technology cards */
.tech-card {
    background: #17233b;
    border: 1px solid #2b3b5a;
    border-radius: 12px;
    padding: 17px;
    text-align: center;
    color: #dbeafe;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 12px;
}

/* Information panel */
.info-panel {
    background: linear-gradient(120deg, #182b4b, #202047);
    border: 1px solid #394b73;
    padding: 22px;
    border-radius: 15px;
    margin-top: 20px;
}

.info-panel h3 {
    margin-top: 0;
    font-size: 17px;
}

.info-panel p {
    margin-bottom: 0;
    font-size: 13px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(100deg, #6653d9, #3978e8);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 650;
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(100deg, #7967ef, #528ef7);
    border: none;
    transform: translateY(-2px);
}

/* Inputs */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #17233b;
    color: white;
    border-radius: 9px;
}

/* Dividers */
hr {
    border-color: #263450;
}

/* Footer */
.footer {
    text-align: center;
    color: #65738f;
    font-size: 12px;
    padding: 25px 0 5px 0;
    border-top: 1px solid #263450;
    margin-top: 35px;
}

/* Hide default decoration */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-brand">🏥 MediPredict AI</div>
    <div class="sidebar-subtitle">Healthcare Intelligence</div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown("---")

    st.markdown("### Navigation")

    page = st.radio(
        "Go to",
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

    st.markdown("---")

    st.markdown("""
    <div style="padding:10px 0;">
        <div style="color:#8494b3;font-size:11px;">
            APPLICATION VERSION
        </div>
        <div style="color:#e2e8f0;font-size:14px;font-weight:600;">
            Version 1.0.0
        </div>
        <br>
        <div style="color:#8494b3;font-size:11px;">
            POWERED BY
        </div>
        <div style="color:#c4b5fd;font-size:13px;">
            Python · Machine Learning · Streamlit
        </div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 4. DASHBOARD
# =====================================================

if page == "Dashboard":

    # Hero section
    st.markdown("""
    <div class="hero">

        <div class="hero-tag">
            ✦ MACHINE LEARNING HEALTHCARE PLATFORM
        </div>

        <h1>
            Smart Multi-Disease<br>
            Prediction System
        </h1>

        <p>
            An intelligent healthcare analytics platform that
            demonstrates machine learning-based prediction across
            four major disease categories.
        </p>

    </div>
    """, unsafe_allow_html=True)

    # Overview
    st.markdown(
        '<div class="section-heading">Platform Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">A quick overview of the project architecture.</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Disease Modules", "04", "Available")

    with col2:
        st.metric("Prediction Models", "04", "Trained")

    with col3:
        st.metric("Technology", "Python", "ML Platform")

    with col4:
        st.metric("Interface", "Streamlit", "Web Application")

    st.write("")

    # Disease modules
    st.markdown(
        '<div class="section-heading">Prediction Modules</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">Explore the four machine learning prediction modules.</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="disease-card">
            <div class="disease-icon">🩸</div>
            <h3>Diabetes Prediction</h3>
            <p>
                Analyze glucose, BMI, age and other health
                parameters using a trained machine learning model.
            </p>
            <span class="card-label">Metabolic Health</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="disease-card">
            <div class="disease-icon">🫘</div>
            <h3>Kidney Disease Prediction</h3>
            <p>
                Evaluate kidney-related health parameters through
                a machine learning classification model.
            </p>
            <span class="card-label">Renal Health</span>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="disease-card">
            <div class="disease-icon">❤️</div>
            <h3>Heart Disease Prediction</h3>
            <p>
                Analyze cardiovascular parameters using
                a trained Logistic Regression model.
            </p>
            <span class="card-label">Cardiovascular Health</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="disease-card">
            <div class="disease-icon">🧬</div>
            <h3>Liver Disease Prediction</h3>
            <p>
                Examine liver-related health parameters using
                a trained Random Forest model.
            </p>
            <span class="card-label">Liver Health</span>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Workflow
    st.markdown(
        '<div class="section-heading">How the Platform Works</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">A simple machine learning prediction workflow.</div>',
        unsafe_allow_html=True
    )

    step1, step2, step3, step4 = st.columns(4)

    with step1:
        st.markdown("""
        <div class="tech-card">
            <h2>01</h2>
            Select Disease
            <p>Choose a prediction module.</p>
        </div>
        """, unsafe_allow_html=True)

    with step2:
        st.markdown("""
        <div class="tech-card">
            <h2>02</h2>
            Enter Data
            <p>Provide the required parameters.</p>
        </div>
        """, unsafe_allow_html=True)

    with step3:
        st.markdown("""
        <div class="tech-card">
            <h2>03</h2>
            ML Analysis
            <p>The trained model processes inputs.</p>
        </div>
        """, unsafe_allow_html=True)

    with step4:
        st.markdown("""
        <div class="tech-card">
            <h2>04</h2>
            View Result
            <p>See the model prediction.</p>
        </div>
        """, unsafe_allow_html=True)

    # Technology section
    st.markdown(
        '<div class="section-heading">Technology Stack</div>',
        unsafe_allow_html=True
    )

    tech1, tech2, tech3, tech4 = st.columns(4)

    with tech1:
        st.markdown('<div class="tech-card">🐍 Python</div>',
                    unsafe_allow_html=True)

    with tech2:
        st.markdown('<div class="tech-card">📊 Pandas & NumPy</div>',
                    unsafe_allow_html=True)

    with tech3:
        st.markdown('<div class="tech-card">🤖 Scikit-learn</div>',
                    unsafe_allow_html=True)

    with tech4:
        st.markdown('<div class="tech-card">🌐 Streamlit</div>',
                    unsafe_allow_html=True)

    # Disclaimer
    st.markdown("""
    <div class="info-panel">
        <h3>⚕️ Important Medical Disclaimer</h3>
        <p>
            This application is developed for academic and educational
            purposes. Its machine learning outputs are experimental
            predictions and must not be used as medical diagnoses or
            for treatment decisions. Always consult a qualified
            healthcare professional.
        </p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 5. DISEASE PAGES
# =====================================================

elif page == "Diabetes Prediction":

    st.title("🩸 Diabetes Prediction")

    st.write("Diabetes prediction module.")

    st.info("Standalone application: diabetes_app.py")

    st.code("streamlit run diabetes_app.py", language="bash")


elif page == "Kidney Disease Prediction":

    st.title("🫘 Kidney Disease Prediction")

    st.write("Kidney disease prediction module.")

    st.info("Standalone application: kidney_app.py")

    st.code("streamlit run kidney_app.py", language="bash")


elif page == "Liver Disease Prediction":

    st.title("🧬 Liver Disease Prediction")

    st.write("Liver disease prediction module.")

    st.info("Standalone application: liver_app.py")

    st.code("streamlit run liver_app.py", language="bash")


elif page == "Heart Disease Prediction":

    st.title("❤️ Heart Disease Prediction")

    st.write("Heart disease prediction module.")

    st.info("Standalone application: heart_app.py")

    st.code("streamlit run heart_app.py", language="bash")


# =====================================================
# 6. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">ABOUT THE PLATFORM</div>
        <h1>Building Smarter Healthcare<br>Experiences with AI</h1>
        <p>
            An academic machine learning project focused on
            multi-disease prediction and healthcare data analysis.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Description")

    st.write("""
    The Smart Multi-Disease Prediction System is a Python-based
    machine learning project designed to demonstrate the use of
    classification algorithms on healthcare datasets.

    It includes four independent prediction modules for diabetes,
    kidney disease, liver disease and heart disease.
    """)

    st.divider()

    st.subheader("Technology Stack")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="tech-card">Python</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="tech-card">Pandas</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="tech-card">NumPy</div>',
                    unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="tech-card">Scikit-learn</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="tech-card">Matplotlib</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="tech-card">Seaborn</div>',
                    unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="tech-card">Streamlit</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="tech-card">Joblib</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="tech-card">Machine Learning</div>',
                    unsafe_allow_html=True)

    st.divider()

    st.subheader("Machine Learning Algorithms")

    st.write("""
    - Logistic Regression
    - Random Forest Classifier
    """)

    st.subheader("Project Modules")

    st.write("""
    1. Diabetes Prediction
    2. Kidney Disease Prediction
    3. Liver Disease Prediction
    4. Heart Disease Prediction
    """)


# =====================================================
# 7. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    <b>MediPredict AI</b><br>
    Smart Multi-Disease Prediction System<br>
    Built with Python · Machine Learning · Streamlit
    <br><br>
    Academic Project | Version 1.0.0
</div>
""", unsafe_allow_html=True)
