"""
Professional Multi-Page Streamlit App for Job Change Prediction
State-of-the-art dashboard showcasing data science prowess

Author: Victor Collins Oppon
Role: Data Scientist
"""

import streamlit as st
from utils.styling import apply_custom_css, create_hero_section

# Page configuration
st.set_page_config(
    page_title="Project Overview - Job Change Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply custom styling
apply_custom_css()

# Sidebar branding
with st.sidebar:
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; padding: 1rem;">
            <h3 style="margin: 0; color: #1e3c72;">Victor Collins Oppon</h3>
            <p style="margin: 0.5rem 0; color: #a0a0a0; font-size: 0.9rem;">Data Scientist</p>
            <p style="margin: 0; font-size: 0.85rem; color: #888;">
                📊 ML Engineering<br>
                💡 Explainable AI<br>
                📈 Business Analytics
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; font-size: 0.8rem; color: #666;">
            <p><strong>Navigation</strong></p>
            <p style="margin: 0.5rem 0;">Use the pages above to explore:</p>
            <ul style="text-align: left; padding-left: 1.5rem; font-size: 0.75rem;">
                <li>Executive Summary</li>
                <li>Data Explorer</li>
                <li>Model Performance</li>
                <li>Predictions</li>
                <li>Explainability</li>
                <li>Business Impact</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Main landing page
def main():
    # Hero section
    st.markdown(
        create_hero_section(
            "🎯 Employee Attrition Prediction Lab",
            "Professional ML Dashboard | LightGBM + Cost Optimization | 79.7% ROC-AUC"
        ),
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Welcome message
    st.markdown(
        """
        ### Welcome to the Employee Attrition Prediction Dashboard

        This is a **state-of-the-art machine learning application** that predicts whether data science
        professionals are likely to seek new employment opportunities. The dashboard showcases:

        - 🤖 **Advanced Machine Learning**: Comparison of 6 algorithms (LightGBM, CatBoost, XGBoost, GBM, Random Forest, Logistic Regression)
        - 💡 **Model Explainability**: SHAP (SHapley Additive exPlanations) for interpretable predictions
        - 📊 **Interactive EDA**: Comprehensive exploratory data analysis with statistical insights
        - 🎯 **Real-time Predictions**: Single and batch scoring with individual explanations
        - 💰 **Business Impact**: ROI calculator linking ML metrics to financial outcomes
        - 📈 **Performance Optimization**: Threshold tuning and calibration analysis

        ---

        ### 📌 Navigation Guide

        **Use the sidebar to navigate between pages:**

        1. **📊 Executive Summary** - High-level overview, key metrics, and model comparison
        2. **🔍 Data Explorer** - Interactive EDA with distributions, correlations, and quality analysis
        3. **🤖 Model Performance** - Deep dive into evaluation metrics, ROC/PR curves, and calibration
        4. **🎯 Predictions** - Real-time scoring with SHAP explanations for individual predictions
        5. **💡 Explainability** - SHAP deep dive with waterfall, force, and dependence plots
        6. **📈 Business Impact** - ROI calculator and cost-benefit analysis

        ---

        ### 📂 Project Context

        **Business Problem**: Help HR teams identify employees at high risk of leaving, enabling
        proactive retention strategies.

        **Dataset**: Kaggle HR Analytics dataset with 19,158 samples and 13 features including
        demographics, education, experience, and employment characteristics.

        **Best Model**: LightGBM classifier achieving:
        - **ROC-AUC**: 0.797 (discrimination capability)
        - **F1 Score**: 0.588 at optimal threshold (0.40)
        - **Precision**: 47% | **Recall**: 77% at optimal threshold
        - **Business Cost**: 0.483 (normalized, with 5:1 FN:FP ratio)

        **Target Distribution**: Imbalanced (75% stay, 25% leave)

        ---

        ### 🚀 Get Started

        **Select a page from the sidebar** to begin exploring the dashboard!

        Recommended flow for first-time users:
        1. Start with **Executive Summary** for overview
        2. Explore **Data Explorer** to understand the dataset
        3. Check **Model Performance** for evaluation details
        4. Try **Predictions** with sample inputs
        5. Dive into **Explainability** for SHAP analysis
        6. Calculate **Business Impact** for ROI insights
        """
    )

    # Quick stats
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Training Samples",
            value="19,158",
            delta="+2,700 test samples",
        )

    with col2:
        st.metric(
            label="Features",
            value="13",
            delta="7 categorical, 2 numeric, 4 engineered",
        )

    with col3:
        st.metric(
            label="Best Model",
            value="LightGBM",
            delta="ROC-AUC: 0.797",
        )

    with col4:
        st.metric(
            label="Class Balance",
            value="25% Leave",
            delta="75% Stay (imbalanced)",
        )

    # Footer
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: #a0a0a0; font-size: 0.9rem;">
            <p>
                <strong>Built with:</strong> Python • Scikit-learn • XGBoost • SHAP • Streamlit • Plotly<br>
                <strong>Developed by:</strong> Victor Collins Oppon | Data Scientist<br>
                📊 Showcasing: ML Pipeline Development | Model Evaluation | Explainable AI | Business Integration
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
