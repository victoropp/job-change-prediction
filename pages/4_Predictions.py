"""Page 4: Predictions - Real-time scoring with SHAP explanations."""

import streamlit as st
import pandas as pd
import numpy as np
from utils.model_loader import load_model, load_threshold, load_data, get_shap_explainer
from utils.styling import apply_custom_css, create_section_header, create_risk_badge, add_sidebar_branding, add_footer
from utils.plotting import plot_gauge_chart
from utils.shap_utils import calculate_shap_values, generate_shap_waterfall, generate_shap_force_plot
from src.preprocessing import engineer_features

# Page config
st.set_page_config(
    page_title="Predictions - Victor Collins Oppon",
    page_icon="🎯",
    layout="wide",
)

apply_custom_css()
add_sidebar_branding()

# Header
st.markdown(create_section_header("🎯 Real-Time Predictions"), unsafe_allow_html=True)
st.markdown(
    """
    **Make predictions with SHAP explanations**
    Single prediction with feature contributions or batch scoring for multiple employees.
    """
)

st.markdown("---")

# Load model and data
model = load_model()
threshold_data = load_threshold()
optimal_threshold = threshold_data.get("optimal_threshold", 0.5)
sample_df, _ = load_data(sample_size=1500)

# Helper function to build options
def build_options(df, column):
    values = [v for v in df[column].dropna().unique().tolist() if v != ""]
    return sorted(values) if values else ["N/A"]

# Tabs for single and batch predictions
tab1, tab2 = st.tabs(["🎯 Single Prediction", "📊 Batch Predictions"])

# TAB 1: Single Prediction
with tab1:
    st.markdown("### Individual Employee Risk Assessment")
    st.markdown("Enter employee characteristics to predict attrition risk with detailed SHAP explanations.")

    with st.form("prediction_form"):
        st.markdown("#### Employee Information")

        # Organize inputs in columns
        col1, col2, col3 = st.columns(3)

        with col1:
            city = st.selectbox("City Code", build_options(sample_df, "city"), help="City where employee works")
            gender = st.selectbox("Gender", build_options(sample_df, "gender"), help="Employee gender")
            relevant_experience = st.selectbox(
                "Relevant Experience",
                build_options(sample_df, "relevent_experience"),
                help="Has relevant data science experience"
            )
            education_level = st.selectbox(
                "Education Level",
                build_options(sample_df, "education_level"),
                help="Highest education level"
            )

        with col2:
            major_discipline = st.selectbox(
                "Major Discipline",
                build_options(sample_df, "major_discipline"),
                help="Field of study"
            )
            experience = st.selectbox(
                "Years of Experience",
                sorted(sample_df["experience"].dropna().unique().tolist()),
                help="Total years of work experience"
            )
            company_size = st.selectbox(
                "Company Size",
                sorted(sample_df["company_size"].dropna().unique().tolist()),
                help="Number of employees in company"
            )
            company_type = st.selectbox(
                "Company Type",
                build_options(sample_df, "company_type"),
                help="Type of company"
            )

        with col3:
            enrolled_university = st.selectbox(
                "University Enrollment",
                build_options(sample_df, "enrolled_university"),
                help="Currently enrolled in university?"
            )
            last_new_job = st.selectbox(
                "Last Job Change",
                sorted(sample_df["last_new_job"].dropna().unique().tolist()),
                help="Years since last job change"
            )
            city_dev_index = st.slider(
                "City Development Index",
                min_value=0.3,
                max_value=1.0,
                value=float(sample_df["city_development_index"].median()),
                step=0.01,
                help="City development index (0.3 to 1.0)"
            )
            training_hours = st.slider(
                "Training Hours",
                min_value=0,
                max_value=336,
                value=int(sample_df["training_hours"].median()),
                help="Hours of training completed"
            )

        submitted = st.form_submit_button("🔮 Predict Attrition Risk", use_container_width=True)

    if submitted:
        # Create input dataframe
        input_data = pd.DataFrame([{
            "city": city,
            "gender": gender,
            "relevent_experience": relevant_experience,
            "enrolled_university": enrolled_university,
            "education_level": education_level,
            "major_discipline": major_discipline,
            "experience": experience,
            "company_size": company_size,
            "company_type": company_type,
            "last_new_job": last_new_job,
            "city_development_index": city_dev_index,
            "training_hours": training_hours,
        }])

        with st.spinner("Generating prediction and explanations..."):
            try:
                # Apply feature engineering (same as training pipeline)
                input_data_processed = engineer_features(input_data)

                # Make prediction
                prediction_proba = model.predict_proba(input_data_processed)[0, 1]
                prediction_class = int(prediction_proba >= optimal_threshold)

                st.markdown("---")
                st.markdown("### 📊 Prediction Results")

                # Display results
                col_a, col_b, col_c = st.columns([1, 1, 1])

                with col_a:
                    # Risk level badge
                    if prediction_proba >= 0.7:
                        risk_level = "High"
                    elif prediction_proba >= 0.4:
                        risk_level = "Medium"
                    else:
                        risk_level = "Low"

                    st.markdown(create_risk_badge(risk_level), unsafe_allow_html=True)
                    st.markdown(f"**Predicted Class**: {'Leave (1)' if prediction_class == 1 else 'Stay (0)'}")

                with col_b:
                    # Probability gauge
                    fig_gauge = plot_gauge_chart(
                        value=prediction_proba,
                        title="Attrition Probability",
                        thresholds={"low": 0.3, "high": 0.7, "optimal": optimal_threshold}
                    )
                    st.plotly_chart(fig_gauge, use_container_width=True)

                with col_c:
                    st.markdown("**Interpretation**:")
                    st.markdown(f"- Probability: **{prediction_proba * 100:.1f}%**")
                    st.markdown(f"- Threshold: **{optimal_threshold:.3f}**")
                    st.markdown(f"- Decision: **{'Flag for retention' if prediction_class == 1 else 'Low priority'}**")

                    if prediction_proba >= 0.7:
                        st.error("⚠️ **High Risk**: Immediate retention intervention recommended!")
                    elif prediction_proba >= 0.4:
                        st.warning("⚡ **Medium Risk**: Monitor and consider proactive engagement.")
                    else:
                        st.success("✅ **Low Risk**: Employee likely to stay.")

                st.markdown("---")

                # SHAP Explanation
                st.markdown("### 💡 Prediction Explanation (SHAP)")

                try:
                    # Get SHAP explainer
                    explainer = get_shap_explainer(model)

                    if explainer is not None:
                        # Calculate SHAP values (use the feature-engineered data)
                        X_processed = model.named_steps["preprocess"].transform(input_data_processed)
                        shap_values = explainer.shap_values(X_processed)

                        # For binary classification, get positive class SHAP values
                        if isinstance(shap_values, list):
                            shap_values_single = shap_values[1][0]
                        else:
                            shap_values_single = shap_values[0]

                        base_value = explainer.expected_value
                        if isinstance(base_value, list):
                            base_value = base_value[1]

                        # Get feature names
                        feature_names = model.named_steps["preprocess"].get_feature_names_out()

                        # Generate SHAP waterfall plot
                        st.markdown("#### Feature Contribution Waterfall")
                        st.markdown("Shows how each feature pushes the prediction from the base value:")

                        fig_waterfall = generate_shap_waterfall(
                            shap_values=shap_values_single,
                            feature_names=feature_names,
                            base_value=base_value,
                            feature_values=X_processed[0],
                            max_display=10
                        )

                        if fig_waterfall:
                            st.pyplot(fig_waterfall)

                        # Feature contribution table
                        st.markdown("#### Top Feature Contributions")

                        # Get top positive and negative contributors
                        abs_shap = np.abs(shap_values_single)
                        sorted_idx = np.argsort(abs_shap)[::-1][:10]

                        contributions = []
                        for idx in sorted_idx:
                            contributions.append({
                                "Feature": feature_names[idx],
                                "SHAP Value": f"{shap_values_single[idx]:+.4f}",
                                "Impact": "Increases Leave Risk" if shap_values_single[idx] > 0 else "Decreases Leave Risk",
                                "Feature Value": f"{X_processed[0, idx]:.2f}" if isinstance(X_processed[0, idx], (int, float)) else str(X_processed[0, idx])
                            })

                        df_contrib = pd.DataFrame(contributions)

                        # Color code by impact
                        def highlight_impact(row):
                            if "Increases" in row["Impact"]:
                                return [''] * len(row)  # Red for positive
                            else:
                                return [''] * len(row)  # Green for negative

                        st.dataframe(df_contrib, use_container_width=True, hide_index=True)

                        st.info(
                            "💡 **How to read SHAP values**: Positive values increase leave probability, "
                            "negative values decrease it. The magnitude shows the strength of the impact."
                        )

                    else:
                        st.warning("SHAP explainer not available for this model.")

                except Exception as e:
                    st.error(f"Error generating SHAP explanation: {e}")

            except Exception as e:
                st.error(f"Error making prediction: {e}")

# TAB 2: Batch Predictions
with tab2:
    st.markdown("### Batch Employee Risk Scoring")
    st.markdown(
        """
        Upload a CSV file with employee data to score multiple employees at once.
        The file should have the same columns as the training data.
        """
    )

    # File uploader
    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        help="CSV file with employee features (same schema as training data)"
    )

    if uploaded_file is not None:
        try:
            # Load uploaded data
            batch_df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded {len(batch_df):,} records from file.")

            # Show preview
            with st.expander("📋 Preview uploaded data (first 10 rows)"):
                st.dataframe(batch_df.head(10), use_container_width=True)

            # Make predictions
            if st.button("🔮 Generate Predictions", use_container_width=True):
                with st.spinner("Scoring employees..."):
                    try:
                        # Apply feature engineering to batch data
                        batch_df_processed = engineer_features(batch_df)

                        # Predict probabilities
                        probabilities = model.predict_proba(batch_df_processed)[:, 1]
                        predictions = (probabilities >= optimal_threshold).astype(int)

                        # Create results dataframe
                        results_df = batch_df.copy()
                        if "enrollee_id" in batch_df.columns:
                            results_df.insert(0, "enrollee_id", batch_df["enrollee_id"])

                        results_df["attrition_probability"] = probabilities
                        results_df["prediction"] = predictions
                        results_df["risk_level"] = pd.cut(
                            probabilities,
                            bins=[0, 0.3, 0.7, 1.0],
                            labels=["Low", "Medium", "High"]
                        )

                        st.markdown("---")
                        st.markdown("### 📊 Prediction Results")

                        # Summary metrics
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("Total Scored", len(results_df))
                        col2.metric("High Risk", len(results_df[results_df["risk_level"] == "High"]))
                        col3.metric("Medium Risk", len(results_df[results_df["risk_level"] == "Medium"]))
                        col4.metric("Low Risk", len(results_df[results_df["risk_level"] == "Low"]))

                        # Risk distribution
                        st.markdown("#### Risk Distribution")
                        risk_counts = results_df["risk_level"].value_counts()

                        import plotly.express as px
                        fig_risk = px.bar(
                            x=risk_counts.index,
                            y=risk_counts.values,
                            labels={"x": "Risk Level", "y": "Count"},
                            color=risk_counts.index,
                            color_discrete_map={"Low": "#2ca02c", "Medium": "#ff9800", "High": "#d62728"},
                            template="plotly_dark",
                        )
                        fig_risk.update_layout(showlegend=False, height=400)
                        st.plotly_chart(fig_risk, use_container_width=True)

                        # Show results table
                        st.markdown("#### Detailed Results")
                        st.dataframe(
                            results_df[["attrition_probability", "prediction", "risk_level"]].head(100),
                            use_container_width=True
                        )

                        # Download button
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Full Results (CSV)",
                            data=csv,
                            file_name="attrition_predictions.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

                    except Exception as e:
                        st.error(f"Error generating predictions: {e}")

        except Exception as e:
            st.error(f"Error loading file: {e}")

# Footer
add_footer("Predictions")
