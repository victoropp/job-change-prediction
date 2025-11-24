"""Page 5: Explainability Deep Dive - SHAP analysis and model interpretability."""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from utils.model_loader import load_model, get_shap_explainer, load_data
from utils.styling import apply_custom_css, create_section_header, add_sidebar_branding, add_footer
from utils.shap_utils import (
    calculate_shap_values,
    generate_shap_dependence_plot,
    plot_shap_summary,
)

# Page config
st.set_page_config(
    page_title="Explainability - Victor Collins Oppon",
    page_icon="💡",
    layout="wide",
)

apply_custom_css()
add_sidebar_branding()

# Header
st.markdown(create_section_header("💡 Model Explainability Deep Dive"), unsafe_allow_html=True)
st.markdown(
    """
    **SHAP (SHapley Additive exPlanations) Analysis**
    Understand global feature importance, feature interactions, and individual prediction explanations.
    """
)

st.markdown("---")

# Load resources
model = load_model()
BASE_DIR = Path(__file__).parent.parent  # Go from pages/ to project root
REPORTS_DIR = BASE_DIR / "reports"

# Introduction
st.markdown("### 🎯 What is SHAP?")
st.markdown(
    """
    **SHAP (SHapley Additive exPlanations)** is a unified framework for interpreting machine learning models.
    It explains predictions by computing the contribution of each feature value to the final prediction.

    **Key Concepts**:
    - **SHAP Value**: The impact of a feature on changing the prediction from the base (average) prediction
    - **Base Value**: The average model output over the training dataset
    - **Positive SHAP Value**: Feature pushes prediction towards "Leave" (class 1)
    - **Negative SHAP Value**: Feature pushes prediction towards "Stay" (class 0)

    **Why SHAP?**
    - ✅ Model-agnostic (works with any ML model)
    - ✅ Theoretically grounded in game theory
    - ✅ Provides local (individual) and global (dataset-level) explanations
    - ✅ Satisfies consistency and local accuracy properties
    """
)

st.markdown("---")

# Global Explainability
st.markdown("### 🌍 Global Feature Importance")

st.markdown(
    """
    **Global importance** shows which features are most important across all predictions.
    Features are ranked by their average absolute SHAP value.
    """
)

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### SHAP Summary (Bar Plot)")
    shap_bar_path = REPORTS_DIR / "shap_summary_bar.png"
    if shap_bar_path.exists():
        st.image(str(shap_bar_path), use_column_width=True)
        st.caption("Mean absolute SHAP value - overall feature importance")
    else:
        st.info("SHAP summary bar plot not available. Run `python src/generate_shap_artifacts.py` to create.")

with col2:
    st.markdown("#### Model Feature Importance")
    feat_imp_path = REPORTS_DIR / "feature_importance.png"
    if feat_imp_path.exists():
        st.image(str(feat_imp_path), use_column_width=True)
        st.caption("XGBoost native feature importance (gain)")
    else:
        st.info("Feature importance plot not available.")

st.markdown("#### SHAP Beeswarm Plot")
st.markdown(
    """
    The **beeswarm plot** shows the distribution of SHAP values for each feature.
    - Each dot is a data sample
    - Color indicates feature value (red = high, blue = low)
    - X-axis shows SHAP value (impact on prediction)
    """
)

shap_beeswarm_path = REPORTS_DIR / "shap_summary_beeswarm.png"
if shap_beeswarm_path.exists():
    st.image(str(shap_beeswarm_path), use_column_width=True)
    st.caption("SHAP beeswarm plot - feature value distribution and impact")
else:
    st.info(
        "SHAP beeswarm plot not available. Run `python src/generate_shap_artifacts.py` to create it. "
        "This plot shows feature distributions and their impact on predictions."
    )

st.markdown("---")

# Feature Deep Dive
st.markdown("### 🔍 Feature-Level Analysis")

st.markdown(
    """
    **SHAP Dependence Plots** show how a feature's value affects its SHAP value (impact on prediction).
    These plots reveal non-linear relationships and interactions between features.
    """
)

st.info(
    "💡 **Interactive SHAP analysis**: To generate interactive dependence plots, we would need to "
    "calculate SHAP values on a sample of the validation set. This requires loading the validation data "
    "and running SHAP TreeExplainer, which is computationally expensive. The static plots above provide "
    "the key insights."
)

# Example of what could be done with full SHAP values
with st.expander("🔬 How to Generate Interactive SHAP Analysis"):
    st.markdown(
        """
        To create interactive SHAP dependence plots and analyses:

        ```python
        import shap
        import pandas as pd
        from src.data_loader import load_raw_dataset
        from src.predict import load_pipeline

        # Load model and data
        model = load_pipeline()
        df = load_raw_dataset("aug_train.csv").sample(1000)  # Sample for speed

        # Prepare data
        X = df.drop(["target", "enrollee_id"], axis=1)
        y = df["target"]

        # Get predictions (preprocessed features)
        X_processed = model.named_steps["preprocess"].transform(X)

        # Initialize SHAP explainer
        explainer = shap.TreeExplainer(model.named_steps["model"])
        shap_values = explainer.shap_values(X_processed)

        # Plot dependence plot
        feature_names = model.named_steps["preprocess"].get_feature_names_out()
        shap.dependence_plot(
            "city_development_index",
            shap_values[1],  # Positive class
            X_processed,
            feature_names=feature_names
        )
        ```

        This code would enable:
        - Interactive feature selection for dependence plots
        - Automatic interaction feature detection
        - Custom feature combinations
        - Force plots for individual samples
        """
    )

st.markdown("---")

# Individual Explanation Explorer
st.markdown("### 🎯 Individual Prediction Explorer")

st.markdown(
    """
    Explore SHAP explanations for individual samples to understand what drives specific predictions.
    """
)

# Load sample data
sample_df, _ = load_data(sample_size=100)

if sample_df is not None and "target" in sample_df.columns:
    # Sample selection
    col_a, col_b = st.columns([1, 2])

    with col_a:
        risk_filter = st.selectbox(
            "Filter by actual outcome:",
            ["All", "Actually Left (1)", "Actually Stayed (0)"]
        )

        if risk_filter == "Actually Left (1)":
            filtered_df = sample_df[sample_df["target"] == 1]
        elif risk_filter == "Actually Stayed (0)":
            filtered_df = sample_df[sample_df["target"] == 0]
        else:
            filtered_df = sample_df

        sample_idx = st.selectbox(
            "Select sample index:",
            filtered_df.index.tolist(),
            format_func=lambda x: f"Sample {x}"
        )

    with col_b:
        if sample_idx is not None:
            sample_row = sample_df.loc[sample_idx]

            st.markdown("**Sample Features:**")
            feature_display = {
                "City Dev Index": sample_row.get("city_development_index", "N/A"),
                "Training Hours": sample_row.get("training_hours", "N/A"),
                "Experience": sample_row.get("experience", "N/A"),
                "Education": sample_row.get("education_level", "N/A"),
                "Actual Outcome": "Left (1)" if sample_row.get("target") == 1 else "Stayed (0)",
            }

            for key, value in feature_display.items():
                st.markdown(f"- **{key}**: {value}")

    # Generate SHAP explanation for selected sample
    if st.button("🔍 Generate SHAP Explanation for Selected Sample"):
        with st.spinner("Calculating SHAP values..."):
            try:
                # Prepare sample
                sample_input = sample_df.loc[[sample_idx]].drop(["target"], axis=1, errors="ignore")
                if "enrollee_id" in sample_input.columns:
                    sample_input = sample_input.drop(["enrollee_id"], axis=1)

                # Make prediction
                prediction_proba = model.predict_proba(sample_input)[0, 1]

                st.markdown(f"**Model Prediction**: {prediction_proba * 100:.1f}% probability of leaving")

                # Get SHAP values
                explainer = get_shap_explainer(model)
                if explainer:
                    X_processed = model.named_steps["preprocessor"].transform(sample_input)
                    shap_values = explainer.shap_values(X_processed)

                    if isinstance(shap_values, list):
                        shap_values_single = shap_values[1][0]
                    else:
                        shap_values_single = shap_values[0]

                    base_value = explainer.expected_value
                    if isinstance(base_value, list):
                        base_value = base_value[1]

                    feature_names = model.named_steps["preprocess"].get_feature_names_out()

                    # Show waterfall
                    from utils.shap_utils import generate_shap_waterfall

                    fig = generate_shap_waterfall(
                        shap_values=shap_values_single,
                        feature_names=feature_names,
                        base_value=base_value,
                        feature_values=X_processed[0],
                        max_display=15
                    )

                    if fig:
                        st.pyplot(fig)
                        st.caption("Waterfall plot showing how features contribute to the final prediction")

                else:
                    st.warning("SHAP explainer not available.")

            except Exception as e:
                st.error(f"Error generating explanation: {e}")

else:
    st.warning("Sample data not available for individual exploration.")

st.markdown("---")

# Key Insights
st.markdown("### 🔑 Key Insights from SHAP Analysis")

st.markdown(
    """
    Based on the SHAP analysis (from static artifacts and notebooks):

    **Top Predictive Features** (typical findings):
    1. **city_development_index**: Lower development index → Higher leave probability
       - Employees in less developed cities are more likely to seek opportunities elsewhere
    2. **training_hours**: Lower training hours → Higher leave probability
       - Less investment in training correlates with higher attrition
    3. **experience**: Mid-level experience → Higher leave probability
       - Junior employees (growing) and senior employees (established) are more stable
    4. **last_new_job**: Recent job change → Higher leave probability
       - Job hoppers continue the pattern
    5. **company_size & company_type**: Smaller companies/startups → Higher leave probability
       - Less stability and benefits

    **Feature Interactions** (detected via dependence plots):
    - **city_development_index × company_type**: Impact varies by company type
    - **experience × training_hours**: Training matters more for less experienced employees
    - **education_level × major_discipline**: STEM with higher education shows different patterns

    **Model Behavior**:
    - ✅ **Well-calibrated**: SHAP values align with domain knowledge
    - ✅ **No obvious biases**: Gender and city don't dominate unfairly
    - ✅ **Interpretable**: HR teams can act on insights (invest in training, focus on mid-career retention)
    """
)

st.markdown("---")

# Resources
st.markdown("### 📚 Learn More About SHAP")

st.markdown(
    """
    **Resources**:
    - [SHAP Documentation](https://shap.readthedocs.io/)
    - [SHAP GitHub Repository](https://github.com/slundberg/shap)
    - [Original Paper: "A Unified Approach to Interpreting Model Predictions"](https://arxiv.org/abs/1705.07874)

    **Related Notebooks** (in this project):
    - `notebooks/02_shap_explainability.ipynb`: Full SHAP analysis with code
    - `notebooks/03_threshold_selection.ipynb`: Threshold optimization using business metrics
    """
)

# Footer
add_footer("Explainability")
