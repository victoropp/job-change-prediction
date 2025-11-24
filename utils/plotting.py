"""Custom plotting utilities for Streamlit dashboard."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
)
import streamlit as st


def create_metric_card(label: str, value: str, delta: str = None, delta_color: str = "normal"):
    """Create a styled metric card.

    Args:
        label: Metric label
        value: Metric value
        delta: Optional delta value
        delta_color: Color for delta ("normal", "inverse", "off")

    Returns:
        Streamlit metric component
    """
    return st.metric(label=label, value=value, delta=delta, delta_color=delta_color)


def plot_confusion_matrix(y_true, y_pred, labels=None, normalize=False):
    """Plot confusion matrix using Plotly.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Class labels
        normalize: Whether to normalize the matrix

    Returns:
        Plotly figure
    """
    cm = confusion_matrix(y_true, y_pred)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    if labels is None:
        labels = ['Stay (0)', 'Leave (1)']

    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 16},
        hovertemplate='Predicted: %{x}<br>Actual: %{y}<br>Count: %{z}<extra></extra>',
    ))

    fig.update_layout(
        title='Confusion Matrix',
        xaxis_title='Predicted Label',
        yaxis_title='True Label',
        height=500,
        template='plotly_white',
    )

    return fig


def plot_roc_curve(y_true, y_pred_proba, model_name="Model"):
    """Plot ROC curve using Plotly.

    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        model_name: Name of the model

    Returns:
        Plotly figure
    """
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    fig = go.Figure()

    # ROC curve
    fig.add_trace(go.Scatter(
        x=fpr,
        y=tpr,
        mode='lines',
        name=f'{model_name} (AUC = {roc_auc:.3f})',
        line=dict(color='darkorange', width=2),
        hovertemplate='FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>',
    ))

    # Diagonal line
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(color='navy', width=2, dash='dash'),
        showlegend=True,
    ))

    fig.update_layout(
        title=f'ROC Curve - {model_name}',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        height=500,
        template='plotly_white',
        legend=dict(x=0.6, y=0.1),
    )

    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1])

    return fig


def plot_pr_curve(y_true, y_pred_proba, optimal_threshold=None, model_name="Model"):
    """Plot Precision-Recall curve using Plotly.

    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        optimal_threshold: Optional threshold to mark on curve
        model_name: Name of the model

    Returns:
        Plotly figure
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)

    fig = go.Figure()

    # PR curve
    fig.add_trace(go.Scatter(
        x=recall,
        y=precision,
        mode='lines',
        name=model_name,
        line=dict(color='darkorange', width=2),
        hovertemplate='Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>',
    ))

    # Mark optimal threshold if provided
    if optimal_threshold is not None:
        # Find closest threshold
        idx = np.argmin(np.abs(thresholds - optimal_threshold))
        fig.add_trace(go.Scatter(
            x=[recall[idx]],
            y=[precision[idx]],
            mode='markers',
            name=f'Optimal Threshold ({optimal_threshold:.3f})',
            marker=dict(color='red', size=12, symbol='star'),
            hovertemplate=f'Threshold: {optimal_threshold:.3f}<br>Recall: {recall[idx]:.3f}<br>Precision: {precision[idx]:.3f}<extra></extra>',
        ))

    # Baseline
    baseline = np.sum(y_true) / len(y_true)
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[baseline, baseline],
        mode='lines',
        name=f'Baseline ({baseline:.3f})',
        line=dict(color='navy', width=2, dash='dash'),
    ))

    fig.update_layout(
        title=f'Precision-Recall Curve - {model_name}',
        xaxis_title='Recall',
        yaxis_title='Precision',
        height=500,
        template='plotly_white',
        legend=dict(x=0.6, y=0.9),
    )

    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1])

    return fig


def plot_gauge_chart(value, title="Probability", max_value=1.0, thresholds=None):
    """Create a gauge chart for probability display.

    Args:
        value: The value to display (0-1)
        title: Chart title
        max_value: Maximum value on gauge
        thresholds: Optional dict with threshold values

    Returns:
        Plotly figure
    """
    if thresholds is None:
        thresholds = {"low": 0.3, "high": 0.7}

    # Determine color based on value
    if value < thresholds["low"]:
        color = "green"
    elif value < thresholds["high"]:
        color = "orange"
    else:
        color = "red"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value * 100,  # Convert to percentage
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 20}},
        number={'suffix': "%", 'font': {'size': 40}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1},
            'bar': {'color': color},
            'steps': [
                {'range': [0, thresholds["low"]*100], 'color': "lightgreen"},
                {'range': [thresholds["low"]*100, thresholds["high"]*100], 'color': "lightyellow"},
                {'range': [thresholds["high"]*100, 100], 'color': "lightcoral"},
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': thresholds.get("optimal", 50) * 100
            }
        }
    ))

    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=60, b=20),
    )

    return fig


def plot_feature_importance(feature_names, importance_values, max_features=20, title="Feature Importance"):
    """Plot feature importance as horizontal bar chart.

    Args:
        feature_names: List of feature names
        importance_values: Importance values
        max_features: Maximum number of features to display
        title: Chart title

    Returns:
        Plotly figure
    """
    # Sort by importance
    sorted_idx = np.argsort(importance_values)[-max_features:]
    sorted_names = [feature_names[i] for i in sorted_idx]
    sorted_values = importance_values[sorted_idx]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=sorted_values,
        y=sorted_names,
        orientation='h',
        marker=dict(
            color=sorted_values,
            colorscale='Viridis',
            showscale=False,
        ),
        text=[f'{v:.4f}' for v in sorted_values],
        textposition='outside',
        hovertemplate='%{y}<br>Importance: %{x:.4f}<extra></extra>',
    ))

    fig.update_layout(
        title=title,
        xaxis_title='Importance',
        yaxis_title='Feature',
        height=max(400, max_features * 25),
        template='plotly_white',
        margin=dict(l=200),
    )

    return fig


def plot_model_comparison(metrics_dict, metric_name='roc_auc'):
    """Plot comparison of models by a specific metric.

    Args:
        metrics_dict: Dictionary with model names as keys and metrics as values
        metric_name: Name of metric to compare

    Returns:
        Plotly figure
    """
    models = list(metrics_dict.keys())
    values = [metrics_dict[model].get(metric_name, 0) for model in models]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=models,
        y=values,
        marker=dict(
            color=values,
            colorscale='Blues',
            showscale=False,
        ),
        text=[f'{v:.4f}' for v in values],
        textposition='outside',
        hovertemplate='%{x}<br>' + metric_name + ': %{y:.4f}<extra></extra>',
    ))

    fig.update_layout(
        title=f'Model Comparison - {metric_name.upper()}',
        xaxis_title='Model',
        yaxis_title=metric_name.replace('_', ' ').title(),
        height=400,
        template='plotly_white',
    )

    return fig


def plot_threshold_metrics(thresholds, precisions, recalls, f1_scores, optimal_threshold=None):
    """Plot how metrics change with threshold.

    Args:
        thresholds: Array of threshold values
        precisions: Precision at each threshold
        recalls: Recall at each threshold
        f1_scores: F1 score at each threshold
        optimal_threshold: Optimal threshold to mark

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=thresholds,
        y=precisions,
        mode='lines',
        name='Precision',
        line=dict(color='blue', width=2),
    ))

    fig.add_trace(go.Scatter(
        x=thresholds,
        y=recalls,
        mode='lines',
        name='Recall',
        line=dict(color='green', width=2),
    ))

    fig.add_trace(go.Scatter(
        x=thresholds,
        y=f1_scores,
        mode='lines',
        name='F1 Score',
        line=dict(color='red', width=2),
    ))

    # Mark optimal threshold
    if optimal_threshold is not None:
        idx = np.argmin(np.abs(thresholds - optimal_threshold))
        fig.add_trace(go.Scatter(
            x=[optimal_threshold],
            y=[f1_scores[idx]],
            mode='markers',
            name='Optimal Threshold',
            marker=dict(color='darkred', size=12, symbol='star'),
        ))

    fig.update_layout(
        title='Metrics vs. Classification Threshold',
        xaxis_title='Threshold',
        yaxis_title='Score',
        height=500,
        template='plotly_white',
        hovermode='x unified',
    )

    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1])

    return fig


def plot_calibration_curve(y_true, y_pred_proba, n_bins=10):
    """Plot calibration curve to assess probability calibration.

    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        n_bins: Number of bins for calibration

    Returns:
        Plotly figure
    """
    from sklearn.calibration import calibration_curve

    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_pred_proba, n_bins=n_bins, strategy='uniform'
    )

    fig = go.Figure()

    # Calibration curve
    fig.add_trace(go.Scatter(
        x=mean_predicted_value,
        y=fraction_of_positives,
        mode='lines+markers',
        name='Model',
        line=dict(color='darkorange', width=2),
        marker=dict(size=8),
        hovertemplate='Predicted: %{x:.3f}<br>Actual: %{y:.3f}<extra></extra>',
    ))

    # Perfect calibration line
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        name='Perfectly Calibrated',
        line=dict(color='navy', width=2, dash='dash'),
    ))

    fig.update_layout(
        title='Calibration Curve',
        xaxis_title='Mean Predicted Probability',
        yaxis_title='Fraction of Positives',
        height=500,
        template='plotly_white',
    )

    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1])

    return fig
