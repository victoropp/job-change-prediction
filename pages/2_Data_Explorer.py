"""Page 2: Data Explorer - Interactive EDA and data quality analysis."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
from utils.model_loader import load_data
from utils.styling import apply_custom_css, create_section_header, add_sidebar_branding, add_footer

# Page config
st.set_page_config(
    page_title="Data Explorer - Victor Collins Oppon",
    page_icon="🔍",
    layout="wide",
)

apply_custom_css()
add_sidebar_branding()

# Header
st.markdown(create_section_header("🔍 Data Explorer"), unsafe_allow_html=True)
st.markdown(
    """
    **Interactive exploratory data analysis**
    Understand feature distributions, correlations, missing values, and class relationships.
    """
)

st.markdown("---")

# Load data
@st.cache_data
def get_full_data():
    train_df, test_df = load_data()
    return train_df, test_df

train_df, test_df = get_full_data()

# Dataset Overview
st.markdown("### 📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Training Samples", f"{len(train_df):,}")
col2.metric("Test Samples", f"{len(test_df):,}" if test_df is not None else "N/A")
col3.metric("Total Features", f"{len(train_df.columns) - 1}")  # Exclude target
col4.metric("Target Variable", "target (0=Stay, 1=Leave)")

st.markdown("<br>", unsafe_allow_html=True)

# Feature types summary
st.markdown("#### Feature Type Summary")
feature_info = []
for col in train_df.columns:
    if col in ["enrollee_id", "target"]:
        continue
    dtype = train_df[col].dtype
    n_unique = train_df[col].nunique()
    missing_pct = (train_df[col].isna().sum() / len(train_df)) * 100

    if dtype == 'object' or n_unique < 15:
        feat_type = "Categorical"
    else:
        feat_type = "Numeric"

    feature_info.append({
        "Feature": col,
        "Type": feat_type,
        "Unique Values": n_unique,
        "Missing %": f"{missing_pct:.1f}%",
        "Data Type": str(dtype),
    })

df_features = pd.DataFrame(feature_info)
st.dataframe(df_features, use_container_width=True, hide_index=True)

st.markdown("---")

# Data Quality Analysis
st.markdown("### 🔍 Data Quality Analysis")

# Missing values heatmap
st.markdown("#### Missing Values by Feature")
missing_data = train_df.isnull().sum().sort_values(ascending=False)
missing_pct = (missing_data / len(train_df)) * 100

# Create missing values bar chart
fig_missing = go.Figure()
fig_missing.add_trace(go.Bar(
    x=missing_pct.index,
    y=missing_pct.values,
    marker_color=['#d62728' if v > 20 else '#ff9800' if v > 5 else '#2ca02c' for v in missing_pct.values],
    text=[f'{v:.1f}%' for v in missing_pct.values],
    textposition='outside',
    hovertemplate='%{x}<br>Missing: %{y:.1f}%<extra></extra>',
))
fig_missing.update_layout(
    title="Missing Values by Feature",
    xaxis_title="Feature",
    yaxis_title="Missing Percentage (%)",
    template="plotly_dark",
    height=400,
)
st.plotly_chart(fig_missing, use_container_width=True)

st.markdown("---")

# Class Distribution
st.markdown("### ⚖️ Target Class Distribution")

col_a, col_b = st.columns([1, 2])

with col_a:
    if "target" in train_df.columns:
        target_counts = train_df["target"].value_counts()
        target_pct = train_df["target"].value_counts(normalize=True) * 100

        st.markdown("**Class Distribution**:")
        st.markdown(f"- **Stay (0)**: {target_counts[0]:,} ({target_pct[0]:.1f}%)")
        st.markdown(f"- **Leave (1)**: {target_counts[1]:,} ({target_pct[1]:.1f}%)")
        st.markdown(f"- **Imbalance Ratio**: {target_counts[0] / target_counts[1]:.2f}:1")

        st.markdown("<br>", unsafe_allow_html=True)
        st.info("📊 **Imbalanced Dataset**: Class imbalance handled via weighted loss functions and stratified sampling.")

with col_b:
    # Pie chart
    fig_pie = go.Figure(data=[go.Pie(
        labels=['Stay (0)', 'Leave (1)'],
        values=target_counts.values,
        marker_colors=['#2ca02c', '#d62728'],
        hole=0.4,
        textinfo='label+percent',
        textfont_size=14,
    )])
    fig_pie.update_layout(
        title="Target Distribution",
        template="plotly_dark",
        height=350,
    )
    st.plotly_chart(fig_pie, use_container_width=True)

st.markdown("---")

# Feature Distributions
st.markdown("### 📈 Feature Distributions")

st.markdown("Explore how features are distributed and how they differ between classes (Stay vs Leave).")

# Feature selector
feature_cols = [col for col in train_df.columns if col not in ["enrollee_id", "target"]]
selected_feature = st.selectbox("Select a feature to analyze:", feature_cols, index=0)

col_left, col_right = st.columns(2)

with col_left:
    # Distribution plot
    if train_df[selected_feature].dtype == 'object' or train_df[selected_feature].nunique() < 15:
        # Categorical feature
        st.markdown(f"#### Distribution of **{selected_feature}**")

        # Count by target
        if "target" in train_df.columns:
            counts = train_df.groupby([selected_feature, "target"]).size().reset_index(name='count')
            fig_dist = px.bar(
                counts,
                x=selected_feature,
                y='count',
                color='target',
                barmode='group',
                color_discrete_map={0: '#2ca02c', 1: '#d62728'},
                labels={'target': 'Class', 'count': 'Count'},
                template="plotly_dark",
            )
        else:
            value_counts = train_df[selected_feature].value_counts().reset_index()
            value_counts.columns = [selected_feature, 'count']
            fig_dist = px.bar(
                value_counts,
                x=selected_feature,
                y='count',
                template="plotly_dark",
            )

        fig_dist.update_layout(height=400)
        st.plotly_chart(fig_dist, use_container_width=True)
    else:
        # Numeric feature
        st.markdown(f"#### Distribution of **{selected_feature}**")

        if "target" in train_df.columns:
            fig_hist = go.Figure()
            for target_val in [0, 1]:
                data = train_df[train_df["target"] == target_val][selected_feature].dropna()
                fig_hist.add_trace(go.Histogram(
                    x=data,
                    name=f'{"Stay" if target_val == 0 else "Leave"}',
                    opacity=0.7,
                    marker_color='#2ca02c' if target_val == 0 else '#d62728',
                ))

            fig_hist.update_layout(
                barmode='overlay',
                template="plotly_dark",
                xaxis_title=selected_feature,
                yaxis_title="Count",
                height=400,
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            fig_hist = px.histogram(
                train_df,
                x=selected_feature,
                template="plotly_dark",
            )
            fig_hist.update_layout(height=400)
            st.plotly_chart(fig_hist, use_container_width=True)

with col_right:
    # Summary statistics
    st.markdown(f"#### Summary Statistics: **{selected_feature}**")

    if train_df[selected_feature].dtype == 'object' or train_df[selected_feature].nunique() < 15:
        # Categorical stats
        value_counts = train_df[selected_feature].value_counts()
        stats_data = {
            "Metric": ["Unique Values", "Most Common", "Most Common Count", "Missing Values", "Missing %"],
            "Value": [
                train_df[selected_feature].nunique(),
                value_counts.index[0] if len(value_counts) > 0 else "N/A",
                value_counts.iloc[0] if len(value_counts) > 0 else 0,
                train_df[selected_feature].isna().sum(),
                f"{train_df[selected_feature].isna().sum() / len(train_df) * 100:.1f}%",
            ]
        }
    else:
        # Numeric stats
        stats_data = {
            "Metric": ["Count", "Mean", "Std Dev", "Min", "25%", "Median", "75%", "Max", "Missing"],
            "Value": [
                train_df[selected_feature].count(),
                f"{train_df[selected_feature].mean():.2f}",
                f"{train_df[selected_feature].std():.2f}",
                f"{train_df[selected_feature].min():.2f}",
                f"{train_df[selected_feature].quantile(0.25):.2f}",
                f"{train_df[selected_feature].median():.2f}",
                f"{train_df[selected_feature].quantile(0.75):.2f}",
                f"{train_df[selected_feature].max():.2f}",
                train_df[selected_feature].isna().sum(),
            ]
        }

    df_stats = pd.DataFrame(stats_data)
    st.dataframe(df_stats, use_container_width=True, hide_index=True)

    # Class-specific analysis
    if "target" in train_df.columns:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Class-Specific Insights**:")

        if train_df[selected_feature].dtype == 'object' or train_df[selected_feature].nunique() < 15:
            # Show top categories by class
            st.markdown("Top categories by class:")
            for target_val in [0, 1]:
                top_cat = train_df[train_df["target"] == target_val][selected_feature].value_counts().head(3)
                st.markdown(f"**{'Stay' if target_val == 0 else 'Leave'}**: {', '.join([f'{k} ({v})' for k, v in top_cat.items()])}")
        else:
            # Show mean by class
            mean_stay = train_df[train_df["target"] == 0][selected_feature].mean()
            mean_leave = train_df[train_df["target"] == 1][selected_feature].mean()
            st.markdown(f"- **Mean (Stay)**: {mean_stay:.2f}")
            st.markdown(f"- **Mean (Leave)**: {mean_leave:.2f}")
            st.markdown(f"- **Difference**: {mean_leave - mean_stay:+.2f}")

st.markdown("---")

# Correlation Analysis
st.markdown("### 🔗 Correlation Analysis")

# Prepare numeric data for correlation
numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
if "enrollee_id" in numeric_cols:
    numeric_cols.remove("enrollee_id")

if len(numeric_cols) > 1:
    corr_matrix = train_df[numeric_cols].corr()

    # Correlation heatmap
    fig_corr = px.imshow(
        corr_matrix,
        text_auto='.2f',
        color_continuous_scale='RdBu_r',
        color_continuous_midpoint=0,
        labels=dict(color="Correlation"),
        template="plotly_dark",
    )
    fig_corr.update_layout(
        title="Feature Correlation Matrix",
        height=600,
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    # Feature-target correlation
    if "target" in numeric_cols:
        st.markdown("#### Feature Correlation with Target")
        target_corr = corr_matrix["target"].drop("target").sort_values(ascending=False)

        fig_target_corr = go.Figure()
        colors = ['#2ca02c' if v > 0 else '#d62728' for v in target_corr.values]
        fig_target_corr.add_trace(go.Bar(
            x=target_corr.index,
            y=target_corr.values,
            marker_color=colors,
            text=[f'{v:.3f}' for v in target_corr.values],
            textposition='outside',
        ))
        fig_target_corr.update_layout(
            title="Feature Correlation with Target (Leave)",
            xaxis_title="Feature",
            yaxis_title="Correlation Coefficient",
            template="plotly_dark",
            height=400,
        )
        st.plotly_chart(fig_target_corr, use_container_width=True)
else:
    st.info("Not enough numeric features for correlation analysis.")

st.markdown("---")

# Bivariate Analysis
st.markdown("### 📊 Bivariate Exploration")

col_x, col_y = st.columns(2)

with col_x:
    x_feature = st.selectbox("X-axis feature:", numeric_cols if numeric_cols else feature_cols, index=0, key="x_feat")

with col_y:
    y_features = [f for f in numeric_cols if f != x_feature] if numeric_cols else [f for f in feature_cols if f != x_feature]
    if y_features:
        y_feature = st.selectbox("Y-axis feature:", y_features, index=0, key="y_feat")
    else:
        y_feature = None

if y_feature:
    # Create scatter plot
    if "target" in train_df.columns:
        fig_scatter = px.scatter(
            train_df.sample(min(5000, len(train_df))),
            x=x_feature,
            y=y_feature,
            color="target",
            color_discrete_map={0: '#2ca02c', 1: '#d62728'},
            labels={'target': 'Class'},
            template="plotly_dark",
            opacity=0.6,
        )
    else:
        fig_scatter = px.scatter(
            train_df.sample(min(5000, len(train_df))),
            x=x_feature,
            y=y_feature,
            template="plotly_dark",
        )

    fig_scatter.update_layout(
        title=f"{x_feature} vs {y_feature}",
        height=500,
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# Footer
add_footer("Data Explorer")
