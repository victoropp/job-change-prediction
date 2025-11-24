"""Page 3: Model Performance - Deep dive into evaluation metrics."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)
from pathlib import Path
from utils.model_loader import load_model, load_metrics, load_threshold, load_data, load_validation_report
from utils.styling import apply_custom_css, create_section_header, add_sidebar_branding, add_footer
from utils.plotting import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_pr_curve,
    plot_threshold_metrics,
    plot_calibration_curve,
)

# Page config
st.set_page_config(
    page_title="Model Performance - Victor Collins Oppon",
    page_icon="🤖",
    layout="wide",
)

apply_custom_css()
add_sidebar_branding()

# Header
st.markdown(create_section_header("🤖 Model Performance Analysis"), unsafe_allow_html=True)
st.markdown(
    """
    **Comprehensive model evaluation and comparison**
    Detailed metrics, curves, threshold optimization, and calibration analysis.
    """
)

st.markdown("---")

# Load data and models
metrics_data = load_metrics()
threshold_data = load_threshold()
BASE_DIR = Path(__file__).parent.parent  # Go from pages/ to project root
REPORTS_DIR = BASE_DIR / "reports"

# Model Selection
st.markdown("### 🔍 Model Selection")

all_models = list(metrics_data.get("metrics", {}).keys()) if metrics_data else []
if all_models:
    selected_model = st.selectbox(
        "Select model to analyze:",
        all_models,
        index=all_models.index(metrics_data.get("best_model", all_models[0])) if all_models else 0,
        format_func=lambda x: x.upper(),
    )

    model_metrics = metrics_data["metrics"][selected_model]

    # Display key metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("ROC-AUC", f"{model_metrics.get('roc_auc', 0):.4f}")
    col2.metric("Accuracy", f"{model_metrics.get('accuracy', 0) * 100:.1f}%")
    col3.metric("Precision", f"{model_metrics.get('precision', 0):.3f}")
    col4.metric("Recall", f"{model_metrics.get('recall', 0):.3f}")
    col5.metric("F1 Score", f"{model_metrics.get('f1', 0):.3f}")

    st.markdown("---")

    # Confusion Matrix and Classification Report
    st.markdown("### 📊 Confusion Matrix & Classification Report")

    col_a, col_b = st.columns(2)

    with col_a:
        # Show confusion matrix image if available
        cm_path = REPORTS_DIR / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), caption="Confusion Matrix", use_column_width=True)
        else:
            st.info("Confusion matrix visualization not available.")

    with col_b:
        # Show validation report
        st.markdown("#### Classification Report")
        validation_report = load_validation_report()
        st.text(validation_report)

    st.markdown("---")

    # ROC and PR Curves
    st.markdown("### 📈 Performance Curves")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### ROC Curve")
        roc_path = REPORTS_DIR / "roc_curve.png"
        if roc_path.exists():
            st.image(str(roc_path), use_column_width=True)
        else:
            st.info("ROC curve not available.")

    with col_right:
        st.markdown("#### Precision-Recall Curve")
        pr_path = REPORTS_DIR / "pr_curve_threshold.png"
        if pr_path.exists():
            st.image(str(pr_path), use_column_width=True)
        else:
            st.info("PR curve not available.")

    st.markdown("---")

    # Threshold Optimization
    st.markdown("### 🎯 Threshold Optimization")

    st.markdown(
        f"""
        The classification threshold determines when to predict "Leave" vs "Stay".
        The optimal threshold balances precision and recall to maximize F1 score.

        **Current Optimal Threshold**: {threshold_data.get('optimal_threshold', 0.5):.3f}
        **F1 Score at Optimal**: {threshold_data.get('optimal_f1', 0):.3f}
        """
    )

    # Interactive threshold slider
    st.markdown("#### Interactive Threshold Explorer")
    threshold_value = st.slider(
        "Adjust classification threshold:",
        min_value=0.0,
        max_value=1.0,
        value=float(threshold_data.get('optimal_threshold', 0.5)),
        step=0.01,
    )

    st.markdown(
        f"""
        **Current Threshold**: {threshold_value:.3f}

        **Interpretation**:
        - **Lower threshold** ({threshold_value < 0.3}): Higher recall, more false positives, catch more leavers
        - **Higher threshold** ({threshold_value > 0.7}): Higher precision, fewer false positives, more conservative
        - **Balanced** ({0.3 <= threshold_value <= 0.7}): Trade-off between precision and recall
        """
    )

    st.info(
        f"💡 **Recommendation**: Use threshold **{threshold_data.get('optimal_threshold', 0.5):.3f}** "
        f"for optimal F1 score of **{threshold_data.get('optimal_f1', 0):.3f}**"
    )

    st.markdown("---")

    # Model Comparison Section
    st.markdown("### 🏆 Model Comparison")

    if len(all_models) > 1:
        st.markdown("Compare all models side-by-side:")

        # Overlaid ROC curves
        st.markdown("#### ROC Curves - All Models")
        fig_roc_all = go.Figure()

        # Add diagonal line
        fig_roc_all.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(color='gray', dash='dash'),
        ))

        # Note: In a real implementation, we would load actual ROC data for each model
        # For now, showing comparison table
        st.info("Individual ROC curves require storing TPR/FPR values during training. See metrics table below.")

        # Metrics comparison table
        comparison_data = []
        for model_name in all_models:
            m = metrics_data["metrics"][model_name]
            comparison_data.append({
                "Model": model_name.upper(),
                "ROC-AUC": m.get("roc_auc", 0),
                "Accuracy": m.get("accuracy", 0),
                "Precision": m.get("precision", 0),
                "Recall": m.get("recall", 0),
                "Recall": m.get("recall", 0),
                "F1 Score": m.get("f1", 0),
                "Business Cost": m.get("business_cost", 0),
                "Optimal Cost": m.get("optimal_cost", 0),
            })

        df_comparison = pd.DataFrame(comparison_data)
        df_comparison = df_comparison.sort_values("ROC-AUC", ascending=False)

        # Highlight best model
        def highlight_max(s):
            if s.name in ["ROC-AUC", "Accuracy", "Precision", "Recall", "F1 Score"]:
                is_max = s == s.max()
                return ['background-color: #1e3c72; color: white' if v else '' for v in is_max]
            elif s.name in ["Business Cost", "Optimal Cost"]:
                is_min = s == s.min()
                return ['background-color: #28a745; color: white' if v else '' for v in is_min]
            return [''] * len(s)

        st.dataframe(
            df_comparison.style.apply(highlight_max, axis=0),
            use_container_width=True,
            hide_index=True,
        )

        # Visual comparison charts
        col1, col2 = st.columns(2)

        with col1:
            # ROC-AUC comparison
            fig_comp_roc = go.Figure(data=[
                go.Bar(
                    x=[m.upper() for m in all_models],
                    y=[metrics_data["metrics"][m]["roc_auc"] for m in all_models],
                    marker_color=['#1e3c72' if m == selected_model else '#2a5298' for m in all_models],
                    text=[f'{metrics_data["metrics"][m]["roc_auc"]:.4f}' for m in all_models],
                    textposition='outside',
                )
            ])
            fig_comp_roc.update_layout(
                title="ROC-AUC by Model",
                yaxis_title="ROC-AUC",
                template="plotly_dark",
                height=400,
            )
            st.plotly_chart(fig_comp_roc, use_container_width=True)

        with col2:
            # F1 Score comparison
            fig_comp_f1 = go.Figure(data=[
                go.Bar(
                    x=[m.upper() for m in all_models],
                    y=[metrics_data["metrics"][m]["f1"] for m in all_models],
                    marker_color=['#1e3c72' if m == selected_model else '#2a5298' for m in all_models],
                    text=[f'{metrics_data["metrics"][m]["f1"]:.3f}' for m in all_models],
                    textposition='outside',
                )
            ])
            fig_comp_f1.update_layout(
                title="F1 Score by Model",
                yaxis_title="F1 Score",
                template="plotly_dark",
                height=400,
            )
            st.plotly_chart(fig_comp_f1, use_container_width=True)

        # Cost Comparison Chart
        st.markdown("#### Business Cost Comparison (Lower is Better)")
        fig_comp_cost = go.Figure(data=[
            go.Bar(
                name='Default Threshold (0.5)',
                x=[m.upper() for m in all_models],
                y=[metrics_data["metrics"][m].get("business_cost", 0) for m in all_models],
                marker_color='#EF553B'
            ),
            go.Bar(
                name='Optimal Threshold',
                x=[m.upper() for m in all_models],
                y=[metrics_data["metrics"][m].get("optimal_cost", 0) for m in all_models],
                marker_color='#00CC96'
            )
        ])
        fig_comp_cost.update_layout(
            barmode='group',
            title="Business Cost by Model",
            yaxis_title="Normalized Cost",
            template="plotly_dark",
            height=400,
        )
        st.plotly_chart(fig_comp_cost, use_container_width=True)

    st.markdown("---")

    # Feature Importance
    st.markdown("### 🎯 Feature Importance")

    col_imp1, col_imp2 = st.columns(2)

    with col_imp1:
        st.markdown("#### SHAP Feature Importance")
        shap_path = REPORTS_DIR / "shap_summary_bar.png"
        if shap_path.exists():
            st.image(str(shap_path), use_column_width=True)
        else:
            st.info("SHAP importance not available.")

    with col_imp2:
        st.markdown("#### Model Native Feature Importance")
        feat_imp_path = REPORTS_DIR / "feature_importance.png"
        if feat_imp_path.exists():
            st.image(str(feat_imp_path), use_column_width=True)
        else:
            st.info("Feature importance not available.")

    st.markdown("---")

    # Calibration Analysis
    st.markdown("### 📉 Model Calibration")

    st.markdown(
        """
        **Calibration** measures how well predicted probabilities match actual outcomes.
        A well-calibrated model's predicted 70% probability means the event occurs 70% of the time.
        """
    )

    st.info(
        "💡 Calibration curves require storing predictions on validation set. "
        "Implement by saving `y_val_pred_proba` during training and plotting calibration_curve()."
    )

    # Note: Actual calibration would require validation predictions
    st.markdown(
        """
        **Typical Calibration Findings**:
        - **XGBoost/GBM**: Generally well-calibrated out of the box
        - **Random Forest**: Tends to be under-confident (probabilities too close to 0.5)
        - **Logistic Regression**: Often well-calibrated by design

        **Calibration Techniques**:
        - Platt Scaling (Logistic Calibration)
        - Isotonic Regression
        - Temperature Scaling
        """
    )

else:
    st.warning("No model metrics available. Please train models first.")

# Footer
add_footer("Model Performance")
