"""Page 1: Executive Summary - High-level overview and key metrics."""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.model_loader import load_model, load_metrics, load_threshold, load_data
from utils.styling import apply_custom_css, create_section_header, create_badge, add_sidebar_branding, add_footer
from utils.plotting import plot_model_comparison

# Page config
st.set_page_config(
    page_title="Executive Summary - Victor Collins Oppon",
    page_icon="📊",
    layout="wide",
)

apply_custom_css()
add_sidebar_branding()

# Header
st.markdown(create_section_header("📊 Executive Summary"), unsafe_allow_html=True)

# Project Overview Section
st.markdown("""
<div style="background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%); padding: 2rem; border-radius: 12px; margin-bottom: 2rem; border-left: 5px solid #0056b3; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);">
    <h3 style="color: #1a1a1a; margin-top: 0; font-size: 1.5rem;">🎯 Project Overview</h3>
    <p style="color: #1a1a1a; font-size: 1.05rem; line-height: 1.7; margin-bottom: 1.5rem;"><strong>Employee Attrition Prediction using Cost-Optimized Machine Learning</strong></p>
    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-top: 1.5rem;">
        <div>
            <h4 style="color: #0056b3; margin-bottom: 0.5rem; font-size: 1.1rem;">💼 Business Problem</h4>
            <p style="color: #1a1a1a; font-size: 0.95rem; line-height: 1.6;">Employee turnover costs companies <strong>$15,000-$25,000 per employee</strong> in recruiting, training, and lost productivity. HR teams need to <strong>proactively identify</strong> employees at risk of leaving to implement targeted retention strategies.</p>
        </div>
        <div>
            <h4 style="color: #0056b3; margin-bottom: 0.5rem; font-size: 1.1rem;">🚀 Solution</h4>
            <p style="color: #1a1a1a; font-size: 0.95rem; line-height: 1.6;">A <strong>cost-optimized ML system</strong> that predicts employee attrition with <strong>79.7% accuracy</strong>, catching <strong>77% of potential leavers</strong> while minimizing false alarms. Uses 6 advanced algorithms with SHAP explainability for transparent decision-making.</p>
        </div>
    </div>
    <div style="margin-top: 1.5rem; padding: 1rem; background-color: white; border-radius: 8px; border: 2px solid #28a745;">
        <h4 style="color: #28a745; margin: 0 0 0.5rem 0; font-size: 1.1rem;">💰 Business Value</h4>
        <p style="color: #1a1a1a; font-size: 0.95rem; line-height: 1.6; margin: 0;">✅ <strong>Reduce turnover costs</strong> by catching 77% of leavers (vs 45% with default threshold)<br>✅ <strong>Optimize retention budget</strong> with 5:1 cost ratio (prioritize high-impact interventions)<br>✅ <strong>Explainable predictions</strong> with SHAP values for HR decision support<br>✅ <strong>Production-ready deployment</strong> via Streamlit dashboard and FastAPI</p>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# Load data
metrics = load_metrics()
threshold_data = load_threshold()
train_df, _ = load_data(sample_size=1000)

# Key Metrics Dashboard
st.markdown("### 🎯 Key Performance Metrics")

col1, col2, col3, col4 = st.columns(4)

# Get best model info
best_model = metrics.get("best_model", "xgboost")
best_metrics = metrics.get("metrics", {}).get(best_model, {})

with col1:
    st.metric(
        label="🏆 Best Model",
        value=best_model.upper(),
        delta="Selected by ROC-AUC",
    )

with col2:
    roc_auc = best_metrics.get("roc_auc", 0.0)
    st.metric(
        label="📈 ROC-AUC Score",
        value=f"{roc_auc:.4f}",
        delta=f"{(roc_auc - 0.5) / 0.5 * 100:.1f}% above random",
    )

with col3:
    optimal_f1 = best_metrics.get("f1", 0.0)
    optimal_threshold = best_metrics.get("optimal_threshold", threshold_data.get('optimal_threshold', 0.5))
    st.metric(
        label="🎯 F1 Score (Optimized)",
        value=f"{optimal_f1:.4f}",
        delta=f"at threshold {optimal_threshold:.3f}",
    )

with col4:
    accuracy = best_metrics.get("accuracy", 0.0)
    st.metric(
        label="✅ Accuracy",
        value=f"{accuracy * 100:.1f}%",
        delta="Validation set",
    )

st.markdown("<br>", unsafe_allow_html=True)

# Second row of metrics
col5, col6, col7, col8 = st.columns(4)

with col5:
    precision = best_metrics.get("precision", 0.0)
    st.metric(
        label="🎯 Precision",
        value=f"{precision:.3f}",
        delta=f"{precision*100:.0f}% of flagged are true leavers",
    )

with col6:
    recall = best_metrics.get("recall", 0.0)
    st.metric(
        label="📊 Recall",
        value=f"{recall:.3f}",
        delta=f"{recall*100:.0f}% of leavers captured",
    )

with col7:
    dataset_size = len(train_df) if train_df is not None else 19158
    st.metric(
        label="📦 Dataset Size",
        value=f"{dataset_size:,}",
        delta="Training samples",
    )

with col8:
    if train_df is not None and "target" in train_df.columns:
        positive_rate = train_df["target"].mean()
        st.metric(
            label="⚖️ Class Balance",
            value=f"{positive_rate * 100:.1f}%",
            delta="Leave rate (imbalanced)",
        )

st.markdown("---")

# Model Comparison Section
st.markdown("### 🤖 Model Comparison")
st.markdown("Performance comparison across all 6 candidate models (with cost optimization):")

if metrics and "metrics" in metrics:
    all_metrics = metrics["metrics"]

    # Create comparison table
    comparison_data = []
    for model_name, model_metrics in all_metrics.items():
        comparison_data.append({
            "Model": model_name.upper(),
            "ROC-AUC": f"{model_metrics.get('roc_auc', 0):.4f}",
            "Accuracy": f"{model_metrics.get('accuracy', 0) * 100:.1f}%",
            "Precision": f"{model_metrics.get('precision', 0):.3f}",
            "Recall": f"{model_metrics.get('recall', 0):.3f}",
            "F1 Score": f"{model_metrics.get('f1', 0):.3f}",
            "Business Cost": f"{model_metrics.get('optimal_cost', 0):.4f}",
        })

    df_comparison = pd.DataFrame(comparison_data)

    # Highlight best model
    def highlight_best(row):
        if row["Model"] == best_model.upper():
            return ['background-color: #1e3c72; color: white'] * len(row)
        return [''] * len(row)

    st.dataframe(
        df_comparison.style.apply(highlight_best, axis=1),
        use_container_width=True,
        hide_index=True,
    )

    # Visual comparison
    st.markdown("<br>", unsafe_allow_html=True)
    col_left, col_right = st.columns(2)

    with col_left:
        # ROC-AUC comparison
        models = [m.upper() for m in all_metrics.keys()]
        roc_aucs = [all_metrics[m].get("roc_auc", 0) for m in all_metrics.keys()]

        fig_roc = go.Figure(data=[
            go.Bar(
                x=models,
                y=roc_aucs,
                marker_color=['#1e3c72' if m == best_model.upper() else '#2a5298' for m in models],
                text=[f'{v:.4f}' for v in roc_aucs],
                textposition='outside',
            )
        ])
        fig_roc.update_layout(
            title="ROC-AUC Comparison",
            yaxis_title="ROC-AUC Score",
            template="plotly_dark",
            height=400,
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with col_right:
        # F1 Score comparison
        f1_scores = [all_metrics[m].get("f1", 0) for m in all_metrics.keys()]

        fig_f1 = go.Figure(data=[
            go.Bar(
                x=models,
                y=f1_scores,
                marker_color=['#1e3c72' if m == best_model.upper() else '#2a5298' for m in models],
                text=[f'{v:.3f}' for v in f1_scores],
                textposition='outside',
            )
        ])
        fig_f1.update_layout(
            title="F1 Score Comparison",
            yaxis_title="F1 Score",
            template="plotly_dark",
            height=400,
        )
        st.plotly_chart(fig_f1, use_container_width=True)

    # Precision vs Recall scatter
    st.markdown("#### Precision-Recall Trade-off")
    precisions = [all_metrics[m].get("precision", 0) for m in all_metrics.keys()]
    recalls = [all_metrics[m].get("recall", 0) for m in all_metrics.keys()]

    fig_scatter = go.Figure()
    for i, model in enumerate(models):
        fig_scatter.add_trace(go.Scatter(
            x=[recalls[i]],
            y=[precisions[i]],
            mode='markers+text',
            name=model,
            text=[model],
            textposition="top center",
            marker=dict(
                size=15,
                color='#1e3c72' if model == best_model.upper() else '#2a5298',
            ),
            hovertemplate=f'<b>{model}</b><br>Recall: {recalls[i]:.3f}<br>Precision: {precisions[i]:.3f}<extra></extra>',
        ))

    fig_scatter.update_layout(
        title="Model Trade-off: Precision vs Recall",
        xaxis_title="Recall (Sensitivity)",
        yaxis_title="Precision (Positive Predictive Value)",
        template="plotly_dark",
        showlegend=False,
        height=500,
    )
    fig_scatter.update_xaxes(range=[0, 1])
    fig_scatter.update_yaxes(range=[0, 1])
    st.plotly_chart(fig_scatter, use_container_width=True)

else:
    st.warning("Model metrics not available. Please train models first.")

st.markdown("---")

# Top Insights
st.markdown("### 💡 Key Insights")

col_a, col_b = st.columns(2)

with col_a:
    st.markdown("#### 🎯 Model Selection Rationale")
    st.markdown(
        f"""
        **{best_model.upper()}** was selected as the best model based on:

        - **Highest ROC-AUC**: {best_metrics.get('roc_auc', 0):.4f} (best discrimination capability)
        - **Balanced Performance**: High recall ({best_metrics.get('recall', 0):.1%}) to catch more leavers
        - **Cost Optimization**: Optimal threshold of {best_metrics.get('optimal_threshold', 0.5):.3f}
          minimizes business cost to {best_metrics.get('optimal_cost', 0):.4f}
        - **Robust to Imbalance**: Handles 75/25 class split with 5:1 FN:FP cost ratio

        **Why ROC-AUC + Cost Optimization?**
        ROC-AUC measures the model's ability to rank predictions correctly, making it ideal for
        imbalanced datasets. Combined with cost optimization (5:1 FN:FP ratio), we prioritize
        catching more leavers while managing retention budget efficiently.
        """
    )

with col_b:
    st.markdown("#### 📊 Business Interpretation")
    if train_df is not None and "target" in train_df.columns:
        n_total = len(train_df)
        n_leave = train_df["target"].sum()
        n_stay = n_total - n_leave

        st.markdown(
            f"""
            **Dataset Profile**:
            - Total employees: {n_total:,}
            - Employees who left: {int(n_leave):,} ({n_leave/n_total*100:.1f}%)
            - Employees who stayed: {int(n_stay):,} ({n_stay/n_total*100:.1f}%)

            **Model Impact**:
            - With **{precision:.1%} precision**: Of 100 flagged employees, ~{int(precision*100)}
              will actually leave
            - With **{recall:.1%} recall**: Model catches ~{int(recall*100)} of every 100 leavers
            - **Trade-off**: Lower threshold increases recall (catch more leavers) but decreases
              precision (more false positives)

            **Recommendation**: Use optimal threshold ({best_metrics.get('optimal_threshold', 0.5):.3f})
            for cost-optimized approach that minimizes business impact with 5:1 FN:FP cost ratio.
            """
        )

st.markdown("---")

# Project Summary
st.markdown("### 📋 Project Summary")

st.markdown(
    """
    **Objective**: Predict employee attrition to enable proactive retention strategies

    **Approach**:
    1. **Data Preprocessing**: Handled missing values, encoded categorical features, engineered ordinal features
    2. **Model Training**: Trained 6 candidate models (LightGBM, CatBoost, XGBoost, GBM, Random Forest, Logistic Regression)
    3. **Cost Optimization**: Implemented 5:1 FN:FP cost ratio to minimize business impact
    4. **Evaluation**: Compared models using ROC-AUC and business cost on stratified validation set
    5. **Threshold Tuning**: Optimized classification threshold to minimize total business cost
    5. **Explainability**: Implemented SHAP for model interpretability
    6. **Deployment**: Built interactive Streamlit dashboard with real-time predictions

    **Technical Highlights**:
    - ✅ Production-quality code with modular architecture
    - ✅ Comprehensive evaluation with multiple metrics
    - ✅ SHAP-based explainability for transparent predictions
    - ✅ Threshold optimization for business objectives
    - ✅ Interactive dashboard for stakeholders

    **Next Steps**: Explore individual pages for deeper analysis:
    - 🔍 **Data Explorer**: Understand feature distributions and quality
    - 🤖 **Model Performance**: Detailed evaluation metrics and curves
    - 🎯 **Predictions**: Make real-time predictions with explanations
    - 💡 **Explainability**: SHAP deep dive for feature importance
    - 📈 **Business Impact**: Calculate ROI and business value
    """
)

# Footer
add_footer("Executive Summary")
