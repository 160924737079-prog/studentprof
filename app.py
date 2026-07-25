import streamlit as st
import pandas as pd
import joblib
import os

# ====================================================
# PAGE CONFIGURATION
# ====================================================

st.set_page_config(
    page_title="Student GPA Prediction",
    page_icon="🎓",
    layout="wide"
)

# ====================================================
# LOAD MODEL
# ====================================================

MODEL_PATH = "student_gpa_prediction.pkl"

if not os.path.exists(MODEL_PATH):
    st.error(f"❌ Model file '{MODEL_PATH}' not found.")
    st.stop()

model = joblib.load(MODEL_PATH)

# ====================================================
# TITLE
# ====================================================

st.title("🎓 Student GPA Prediction System")
st.write("Predict a student's GPA using Machine Learning.")

# ====================================================
# SIDEBAR INPUTS
# ====================================================

st.sidebar.header("Enter Student Details")

age = st.sidebar.number_input(
    "Age",
    min_value=16,
    max_value=35,
    value=20
)

department = st.sidebar.selectbox(
    "Department",
    [
        "CSE",
        "ECE",
        "EEE",
        "ME",
        "CE",
        "IT",
        "AI",
        "DS"
    ]
)

semester = st.sidebar.selectbox(
    "Current Semester",
    [1,2,3,4,5,6,7,8]
)

attendance = st.sidebar.slider(
    "Attendance Percentage",
    0,
    100,
    80
)

study_hours = st.sidebar.slider(
    "Daily Study Hours",
    0.0,
    12.0,
    4.0,
    step=0.5
)

previous_gpa = st.sidebar.slider(
    "Previous Semester GPA",
    0.0,
    10.0,
    7.5,
    step=0.1
)

assignment = st.sidebar.slider(
    "Assignment Completion (%)",
    0,
    100,
    85
)

# ====================================================
# CREATE INPUT DATAFRAME
# ====================================================

input_df = pd.DataFrame({
    "Age": [age],
    "Department": [department],
    "Current_Semester": [semester],
    "Attendance_Percentage": [attendance],
    "Daily_Study_Hours": [study_hours],
    "Previous_Semester_GPA": [previous_gpa],
    "Assignment_Completion": [assignment]
})

# ====================================================
# SHOW INPUT
# ====================================================

st.subheader("Student Details")

st.dataframe(input_df, use_container_width=True)

# ====================================================
# PREDICTION
# ====================================================

if st.button("Predict GPA"):

    prediction = model.predict(input_df)[0]

    st.success(f"🎯 Predicted GPA : **{prediction:.2f}**")

    if prediction >= 9:
        st.balloons()
        st.success("🌟 Excellent Performance")

    elif prediction >= 8:
        st.success("✅ Very Good Performance")

    elif prediction >= 7:
        st.info("👍 Good Performance")

    elif prediction >= 6:
        st.warning("⚠ Average Performance")

    else:
        st.error("🚨 Needs Improvement")

# ====================================================
# FOOTER
# ====================================================

st.markdown("---")
st.markdown(
    "<center>Student GPA Prediction System | Developed using Streamlit & Scikit-Learn</center>",
    unsafe_allow_html=True
)