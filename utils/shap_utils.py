"""SHAP visualization utilities for model explainability."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from typing import Any, Dict, Optional


def calculate_shap_values(explainer, X, model=None):
    """Calculate SHAP values for given samples.

    Args:
        explainer: SHAP explainer instance
        X: Feature matrix (can be raw or preprocessed)
        model: Optional model for preprocessing

    Returns:
        SHAP values array
    """
    try:
        # If model has preprocessing, transform X first
        if model and hasattr(model, "named_steps"):
            if "preprocess" in model.named_steps:
                X_processed = model.named_steps["preprocess"].transform(X)
            else:
                X_processed = X
        else:
            X_processed = X

        # Calculate SHAP values
        shap_values = explainer.shap_values(X_processed)

        # For binary classification, some models return list of arrays
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Positive class

        return shap_values
    except Exception as e:
        st.error(f"Error calculating SHAP values: {e}")
        return None


def generate_shap_waterfall(shap_values, feature_names, base_value, feature_values, max_display=10):
    """Generate SHAP waterfall plot for a single prediction.

    Args:
        shap_values: SHAP values for single instance
        feature_names: List of feature names
        base_value: Base value (expected value)
        feature_values: Actual feature values for the instance
        max_display: Maximum number of features to display

    Returns:
        Matplotlib figure
    """
    try:
        # Sort by absolute SHAP value
        abs_shap = np.abs(shap_values)
        sorted_idx = np.argsort(abs_shap)[::-1][:max_display]

        # Get top features
        top_features = [feature_names[i] for i in sorted_idx]
        top_shap = [shap_values[i] for i in sorted_idx]
        top_values = [feature_values[i] for i in sorted_idx]

        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))

        # Calculate cumulative values
        cumulative = [base_value]
        for shap_val in top_shap:
            cumulative.append(cumulative[-1] + shap_val)

        # Plot waterfall
        y_pos = np.arange(len(top_features) + 2)
        colors = ['#1f77b4' if val > 0 else '#ff7f0e' for val in top_shap]

        # Base value
        ax.barh(0, base_value, color='lightgray', label='Base value')

        # Feature contributions
        for i, (feat, shap_val, feat_val) in enumerate(zip(top_features, top_shap, top_values)):
            color = '#1f77b4' if shap_val > 0 else '#ff7f0e'
            ax.barh(i + 1, shap_val, left=cumulative[i], color=color)
            ax.text(cumulative[i + 1], i + 1, f'{shap_val:+.3f}',
                   va='center', ha='left' if shap_val > 0 else 'right', fontsize=8)

        # Final prediction
        final_value = cumulative[-1]
        ax.barh(len(top_features) + 1, final_value, color='darkgreen', label='Prediction')

        # Labels
        labels = ['Base value'] + [f'{f}={v:.2f}' if isinstance(v, (int, float)) else f'{f}={v}'
                                   for f, v in zip(top_features, top_values)] + ['Final prediction']
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel('SHAP value (impact on prediction)', fontsize=10)
        ax.set_title('SHAP Waterfall Plot - Feature Contributions', fontsize=12, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        return fig
    except Exception as e:
        st.error(f"Error generating waterfall plot: {e}")
        return None


def generate_shap_force_plot(explainer, shap_values, feature_names, base_value, feature_values):
    """Generate SHAP force plot visualization.

    Args:
        explainer: SHAP explainer
        shap_values: SHAP values for single instance
        feature_names: List of feature names
        base_value: Base value
        feature_values: Feature values for the instance

    Returns:
        Streamlit component with force plot
    """
    try:
        # Create matplotlib version of force plot
        fig, ax = plt.subplots(figsize=(12, 3))

        # Sort features by absolute impact
        abs_shap = np.abs(shap_values)
        sorted_idx = np.argsort(abs_shap)[::-1]

        # Separate positive and negative contributions
        pos_idx = [i for i in sorted_idx if shap_values[i] > 0][:10]
        neg_idx = [i for i in sorted_idx if shap_values[i] < 0][:10]

        # Plot positive contributions (pushing towards 1)
        pos_cum = base_value
        for i in pos_idx:
            width = shap_values[i]
            ax.barh(0, width, left=pos_cum, height=0.5, color='#ff4444', alpha=0.7)
            ax.text(pos_cum + width/2, 0, feature_names[i][:15], ha='center', va='center',
                   fontsize=7, color='white', fontweight='bold')
            pos_cum += width

        # Plot negative contributions (pushing towards 0)
        neg_cum = base_value
        for i in neg_idx:
            width = shap_values[i]
            ax.barh(0, width, left=neg_cum + width, height=0.5, color='#4444ff', alpha=0.7)
            ax.text(neg_cum + width/2, 0, feature_names[i][:15], ha='center', va='center',
                   fontsize=7, color='white', fontweight='bold')
            neg_cum += width

        # Add base value and final prediction markers
        ax.axvline(base_value, color='gray', linestyle='--', linewidth=2, label=f'Base: {base_value:.3f}')
        final_pred = base_value + np.sum(shap_values)
        ax.axvline(final_pred, color='green', linestyle='--', linewidth=2, label=f'Prediction: {final_pred:.3f}')

        ax.set_xlim([min(0, final_pred - 0.1), max(1, final_pred + 0.1)])
        ax.set_ylim([-1, 1])
        ax.set_xlabel('Prediction Score', fontsize=10)
        ax.set_title('SHAP Force Plot - Feature Push/Pull', fontsize=12, fontweight='bold')
        ax.legend(loc='upper right')
        ax.set_yticks([])
        ax.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        return fig
    except Exception as e:
        st.error(f"Error generating force plot: {e}")
        return None


def generate_shap_dependence_plot(shap_values, feature_values, feature_names, feature_idx, interaction_idx=None):
    """Generate SHAP dependence plot for a feature.

    Args:
        shap_values: SHAP values matrix (n_samples x n_features)
        feature_values: Feature values matrix (n_samples x n_features)
        feature_names: List of feature names
        feature_idx: Index of feature to plot
        interaction_idx: Optional index of interaction feature for coloring

    Returns:
        Plotly figure
    """
    try:
        feature_name = feature_names[feature_idx]

        # Get feature values and SHAP values
        x_values = feature_values[:, feature_idx]
        y_values = shap_values[:, feature_idx]

        # Determine interaction feature
        if interaction_idx is None:
            # Auto-select interaction feature (most correlated)
            correlations = []
            for i in range(len(feature_names)):
                if i != feature_idx:
                    corr = np.corrcoef(shap_values[:, feature_idx], feature_values[:, i])[0, 1]
                    correlations.append((i, abs(corr)))
            interaction_idx = max(correlations, key=lambda x: x[1])[0] if correlations else 0

        interaction_name = feature_names[interaction_idx]
        color_values = feature_values[:, interaction_idx]

        # Create scatter plot
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=x_values,
            y=y_values,
            mode='markers',
            marker=dict(
                size=6,
                color=color_values,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title=interaction_name[:20]),
                line=dict(width=0.5, color='white')
            ),
            text=[f'{feature_name}: {x:.2f}<br>{interaction_name}: {c:.2f}<br>SHAP: {y:.3f}'
                  for x, c, y in zip(x_values, color_values, y_values)],
            hovertemplate='%{text}<extra></extra>',
            name=''
        ))

        fig.update_layout(
            title=f'SHAP Dependence Plot: {feature_name}',
            xaxis_title=feature_name,
            yaxis_title=f'SHAP value for {feature_name}',
            hovermode='closest',
            height=500,
            template='plotly_white'
        )

        return fig
    except Exception as e:
        st.error(f"Error generating dependence plot: {e}")
        return None


def plot_shap_summary(shap_values, feature_values, feature_names, plot_type='bar', max_display=20):
    """Generate SHAP summary plot (bar or beeswarm).

    Args:
        shap_values: SHAP values matrix
        feature_values: Feature values matrix
        feature_names: List of feature names
        plot_type: 'bar' or 'dot' (beeswarm)
        max_display: Maximum features to display

    Returns:
        Matplotlib figure
    """
    try:
        fig, ax = plt.subplots(figsize=(10, 8))

        if plot_type == 'bar':
            # Mean absolute SHAP values
            mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
            sorted_idx = np.argsort(mean_abs_shap)[-max_display:]

            y_pos = np.arange(len(sorted_idx))
            ax.barh(y_pos, mean_abs_shap[sorted_idx], color='steelblue')
            ax.set_yticks(y_pos)
            ax.set_yticklabels([feature_names[i] for i in sorted_idx], fontsize=9)
            ax.set_xlabel('Mean |SHAP value|', fontsize=10)
            ax.set_title('Feature Importance (SHAP)', fontsize=12, fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
        else:
            # Beeswarm plot
            shap.summary_plot(shap_values, feature_values, feature_names=feature_names,
                            plot_type='dot', max_display=max_display, show=False)
            fig = plt.gcf()

        plt.tight_layout()
        return fig
    except Exception as e:
        st.error(f"Error generating summary plot: {e}")
        return None
