"""Utility modules for Streamlit app."""

from .model_loader import (
    load_model,
    load_metrics,
    load_threshold,
    load_data,
    get_shap_explainer,
)
from .shap_utils import (
    generate_shap_waterfall,
    generate_shap_force_plot,
    generate_shap_dependence_plot,
    calculate_shap_values,
)
from .plotting import (
    create_metric_card,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_pr_curve,
    plot_gauge_chart,
    plot_feature_importance,
)
from .styling import apply_custom_css, get_color_scheme, add_sidebar_branding, add_footer

__all__ = [
    "load_model",
    "load_metrics",
    "load_threshold",
    "load_data",
    "get_shap_explainer",
    "generate_shap_waterfall",
    "generate_shap_force_plot",
    "generate_shap_dependence_plot",
    "calculate_shap_values",
    "create_metric_card",
    "plot_confusion_matrix",
    "plot_roc_curve",
    "plot_pr_curve",
    "plot_gauge_chart",
    "plot_feature_importance",
    "apply_custom_css",
    "get_color_scheme",
    "add_sidebar_branding",
    "add_footer",
]
