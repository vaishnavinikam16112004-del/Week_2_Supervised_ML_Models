
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import subprocess
import sys
import os

st.set_page_config(
    page_title="Supervised ML Models",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Supervised Machine Learning Models")
st.write("Week 2 - Cognifyz Technologies Internship")

st.markdown("---")

st.header("Project Overview")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Regression Models")
    st.write("""
    - Linear Regression
    - Decision Tree Regressor
    - Random Forest Regressor
    - KNN Regressor
    """)

with col2:
    st.subheader("Classification Models")
    st.write("""
    - Logistic Regression
    - Decision Tree Classifier
    - Random Forest Classifier
    - KNN Classifier
    """)

st.markdown("---")

st.header("Run Machine Learning Models")

if st.button("Train Models", type="primary"):
    with st.spinner("Training models... Please wait"):
        result = subprocess.run(
            [sys.executable, "main.py"],
            capture_output=True,
            text=True
        )

    if result.returncode == 0:
        st.success("Models trained successfully!")
        st.text_area("Training Results", result.stdout, height=300)
    else:
        st.error("Training failed. Check the error below.")
        st.code(result.stderr)

st.markdown("---")

st.header("Model Comparison Results")

for filename, title in [
    ("regression_results.csv", "Regression Results"),
    ("classification_results.csv", "Classification Results")
]:
    path = os.path.join("output", filename)
    if os.path.exists(path):
        st.subheader(title)
        st.dataframe(pd.read_csv(path), use_container_width=True)
    else:
        st.info(f"{filename} will appear after training.")

st.header("Performance Graphs")

for filename, title in [
    ("regression_comparison.png", "Regression Comparison"),
    ("classification_comparison.png", "Classification Comparison"),
    ("classification_confusion_matrix.png", "Confusion Matrix")
]:
    path = os.path.join("output", filename)
    if os.path.exists(path):
        st.subheader(title)
        st.image(path, use_container_width=True)

st.markdown("---")
st.caption("Cognifyz Technologies | Week 2 Machine Learning Internship")
