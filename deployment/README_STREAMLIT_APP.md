# Professional Streamlit Dashboard - Job Change Prediction

## 🎯 Overview

This is a **state-of-the-art, multi-page Streamlit application** for employee attrition prediction. The dashboard showcases advanced data science capabilities including machine learning, model explainability (SHAP), and business impact analysis.

### Key Features

- 🤖 **Advanced ML**: Comparison of 4 algorithms (XGBoost, GBM, Random Forest, Logistic Regression)
- 💡 **Explainability**: SHAP (SHapley Additive exPlanations) for interpretable predictions
- 📊 **Interactive EDA**: Comprehensive exploratory data analysis
- 🎯 **Real-time Predictions**: Single and batch scoring with explanations
- 💰 **Business Impact**: ROI calculator and cost-benefit analysis
- 📈 **Performance Analysis**: Threshold optimization, calibration, and evaluation metrics

---

## 📁 Application Structure

```
deployment/
├── streamlit_app.py          # Main landing page with navigation
├── pages/                     # Multi-page app structure
│   ├── 1_📊_Executive_Summary.py
│   ├── 2_🔍_Data_Explorer.py
│   ├── 3_🤖_Model_Performance.py
│   ├── 4_🎯_Predictions.py
│   ├── 5_💡_Explainability.py
│   └── 6_📈_Business_Impact.py
├── utils/                     # Utility modules
│   ├── __init__.py
│   ├── model_loader.py       # Centralized model/data loading with caching
│   ├── shap_utils.py         # SHAP visualization utilities
│   ├── plotting.py           # Custom plotting functions
│   └── styling.py            # CSS and theme utilities
└── api.py                     # FastAPI endpoint (separate deployment)
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd "C:\Users\victo\Documents\Data_Science_Projects\Data Science Portfolio Projects\projects\job_change_prediction"

pip install -r requirements.txt
```

### 2. Train Models (if not already done)

```bash
python src/train.py
python src/generate_reports.py
python src/generate_shap_artifacts.py
```

This will create:
- `models/best_model.joblib` - Trained XGBoost pipeline
- `models/metrics.json` - Model performance metrics
- `reports/*.png` - Visualization artifacts
- `reports/threshold_selection.json` - Optimal threshold data

### 3. Launch the Dashboard

```bash
cd deployment
streamlit run streamlit_app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 📄 Page Details

### Landing Page (streamlit_app.py)

**Purpose**: Welcome page with navigation guide and project overview

**Features**:
- Project context and business problem
- Navigation guide to all pages
- Quick statistics (dataset size, model performance)
- Technology stack information

---

### Page 1: 📊 Executive Summary

**Purpose**: High-level overview for business stakeholders

**Features**:
- Key performance metrics dashboard (ROC-AUC, F1, Precision, Recall, Accuracy)
- Model comparison table (all 4 models side-by-side)
- Visual comparisons (ROC-AUC bars, F1 bars, Precision-Recall scatter)
- Model selection rationale and business interpretation
- Project summary and next steps

**Audience**: Executives, non-technical stakeholders, decision-makers

---

### Page 2: 🔍 Data Explorer

**Purpose**: Interactive exploratory data analysis

**Features**:
- **Dataset Overview**: Shape, feature types, missing value summary
- **Data Quality Analysis**: Missing values visualization, feature type breakdown
- **Class Distribution**: Target balance analysis with pie charts
- **Feature Distributions**: Interactive feature selection with class overlays
- **Correlation Analysis**: Heatmap and feature-target correlations
- **Bivariate Exploration**: Scatter plots with feature selection

**Audience**: Data scientists, analysts, technical stakeholders

**Insights Provided**:
- Data quality issues (missing values, imbalance)
- Feature relationships with target
- Class separation patterns

---

### Page 3: 🤖 Model Performance

**Purpose**: Deep dive into model evaluation

**Features**:
- **Model Selection**: Dropdown to analyze any of the 4 models
- **Key Metrics**: ROC-AUC, Accuracy, Precision, Recall, F1
- **Confusion Matrix**: Visual and textual classification report
- **Performance Curves**: ROC and Precision-Recall curves
- **Threshold Optimization**: Interactive slider with live metric updates
- **Model Comparison**: Side-by-side metrics, overlaid charts
- **Feature Importance**: SHAP and model-native importance

**Audience**: ML engineers, data scientists, technical reviewers

**Insights Provided**:
- Model discrimination capability (ROC-AUC)
- Precision-recall trade-offs
- Optimal operating threshold
- Feature importance rankings

---

### Page 4: 🎯 Predictions

**Purpose**: Real-time scoring with explainability

**Features**:

**Tab 1: Single Prediction**
- Input form for 12 employee features
- Risk level badge (High/Medium/Low)
- Probability gauge chart
- **SHAP Waterfall Plot**: Feature-by-feature contribution
- **Feature Contribution Table**: Top 10 positive/negative drivers
- Actionable recommendations

**Tab 2: Batch Predictions**
- CSV upload for bulk scoring
- Risk distribution visualization
- Summary statistics (high/medium/low risk counts)
- Download results as CSV

**Audience**: HR teams, managers, business users

**Use Cases**:
- Identify high-risk employees for retention
- Understand what drives individual attrition risk
- Score entire employee populations

---

### Page 5: 💡 Explainability Deep Dive

**Purpose**: SHAP analysis and model interpretability

**Features**:
- **SHAP Introduction**: Explanation of SHAP methodology
- **Global Importance**: SHAP summary plots (bar and beeswarm)
- **Feature Deep Dive**: SHAP dependence plots (static from artifacts)
- **Individual Explorer**: Select samples and generate SHAP waterfall plots
- **Key Insights**: Interpretation of feature impacts
- **Learning Resources**: Links to SHAP documentation and papers

**Audience**: Data scientists, ML engineers, researchers

**Insights Provided**:
- Global feature importance rankings
- Feature interaction effects
- Non-linear relationships
- Individual prediction explanations

---

### Page 6: 📈 Business Impact Calculator

**Purpose**: ROI and cost-benefit analysis

**Features**:
- **Business Parameters**: Configure costs (turnover, intervention, success rate)
- **Threshold Selection**: Interactive slider to adjust classification threshold
- **Financial Impact**: Real-time calculations of savings, costs, net benefit, ROI
- **Confusion Matrix Breakdown**: TP, FP, TN, FN with financial interpretation
- **Scenario Comparison**: Compare baseline, conservative, optimal, aggressive strategies
- **Break-even Analysis**: Minimum success rate and maximum intervention cost
- **Strategic Recommendations**: Actionable insights based on calculations

**Audience**: Business leaders, finance teams, HR executives

**Use Cases**:
- Justify ML investment with ROI projections
- Optimize retention budget allocation
- Set operational thresholds based on business constraints

---

## 🛠 Technical Architecture

### Caching Strategy

**Resource Caching** (`@st.cache_resource`):
- Model loading (`load_model()`)
- SHAP explainer initialization (`get_shap_explainer()`)

**Data Caching** (`@st.cache_data`):
- Metrics and threshold loading
- Dataset loading with sampling
- Expensive computations (SHAP values, plots)

**Benefits**:
- Fast page navigation (no reloading)
- Efficient memory usage
- Improved user experience

### Utility Modules

**`model_loader.py`**:
- Centralized model/data loading
- Consistent caching across pages
- Path management
- SHAP explainer initialization

**`shap_utils.py`**:
- SHAP waterfall plot generation
- SHAP force plot generation
- SHAP dependence plot generation
- SHAP value calculation

**`plotting.py`**:
- Confusion matrix (Plotly interactive)
- ROC/PR curves (Plotly interactive)
- Gauge charts for probabilities
- Feature importance plots
- Model comparison charts
- Threshold metrics visualization
- Calibration curves

**`styling.py`**:
- Custom CSS injection
- Color scheme definition
- Hero section templates
- Badge creation
- Risk level styling

### Design Patterns

**Multi-Page Architecture**:
- Streamlit's native `pages/` directory structure
- Automatic sidebar navigation
- Shared state via caching
- Independent page loading

**Modular Code**:
- DRY principle (utility functions)
- Separation of concerns (utils vs pages)
- Reusable components
- Easy maintenance and testing

---

## 🎨 Styling & UX

### Theme

- **Dark Mode**: Professional dark background (#0e1117)
- **Accent Colors**: Blues (#1e3c72, #2a5298) for trust and professionalism
- **Status Colors**: Green (success), Yellow (warning), Red (danger)
- **Gradients**: Subtle gradients for hero sections

### Interactive Elements

- **Plotly Charts**: Zoom, pan, hover tooltips
- **Streamlit Widgets**: Sliders, selectboxes, file uploaders
- **Real-time Updates**: Instant feedback on parameter changes
- **Progress Indicators**: Spinners for long computations

### Responsive Design

- **Column Layouts**: Adaptive to screen width
- **Card-based UI**: Organized information blocks
- **Metric Cards**: Highlighted KPIs
- **Expandable Sections**: Collapse/expand for detail

---

## 📊 Key Performance Indicators

### Model Performance
- **ROC-AUC**: 0.795 (XGBoost)
- **F1 Score**: 0.592 (optimized threshold)
- **Precision**: 59% (default threshold)
- **Recall**: 45% (default threshold)
- **Optimal Threshold**: 0.274

### Dataset Characteristics
- **Training Samples**: 19,158
- **Test Samples**: 2,700
- **Features**: 13 (7 categorical, 2 numeric, 4 engineered)
- **Class Balance**: 25% Leave, 75% Stay (imbalanced)

### Business Value (Example)
- **Net Benefit**: Varies by configuration (see Business Impact page)
- **ROI**: Typically 50-200% with realistic parameters
- **Employees Saved**: Depends on threshold and intervention success rate

---

## 🔧 Customization Guide

### Adding a New Page

1. Create file: `deployment/pages/7_🔥_Your_Page.py`
2. Import utilities: `from utils import ...`
3. Set page config:
   ```python
   st.set_page_config(title="Your Page", page_icon="🔥", layout="wide")
   apply_custom_css()
   ```
4. Add content with sections and visualizations
5. Page automatically appears in sidebar

### Modifying Styling

Edit `utils/styling.py`:
- `get_color_scheme()`: Change colors
- `apply_custom_css()`: Modify CSS rules
- Add new templates (badges, cards, etc.)

### Adding New Plots

Add functions to `utils/plotting.py`:
```python
def plot_my_chart(data):
    fig = go.Figure(...)
    return fig
```

Import and use in pages:
```python
from utils.plotting import plot_my_chart
fig = plot_my_chart(data)
st.plotly_chart(fig)
```

---

## 🐛 Troubleshooting

### Model Not Loading

**Error**: `Model file not found`

**Solution**:
```bash
python src/train.py  # Train model first
```

### SHAP Explainer Errors

**Error**: `Could not initialize SHAP explainer`

**Solution**:
- Ensure model is XGBoost/tree-based
- Check that model pipeline has `named_steps`
- Verify SHAP package is installed: `pip install shap>=0.44`

### Missing Artifacts

**Error**: `Image not found` in reports

**Solution**:
```bash
python src/generate_reports.py  # Generate visualizations
python src/generate_shap_artifacts.py  # Generate SHAP plots
```

### Port Already in Use

**Error**: `Address already in use`

**Solution**:
```bash
streamlit run streamlit_app.py --server.port 8502  # Use different port
```

### Slow Performance

**Issue**: Pages loading slowly

**Solutions**:
- Reduce sample size in `load_data(sample_size=500)`
- Check caching is working (`@st.cache_data`)
- Close other Streamlit apps
- Clear cache: Settings → Clear Cache

---

## 📚 Development Roadmap

### Completed ✅
- [x] Multi-page architecture
- [x] Executive summary dashboard
- [x] Interactive EDA
- [x] Model performance analysis
- [x] Real-time predictions with SHAP
- [x] SHAP explainability deep dive
- [x] Business impact calculator
- [x] Professional styling and UX
- [x] Comprehensive documentation

### Future Enhancements 🚀
- [ ] User authentication and roles
- [ ] Prediction history tracking
- [ ] Model monitoring dashboard (drift detection)
- [ ] A/B testing framework for thresholds
- [ ] Integration with HR systems (API)
- [ ] Export PDF reports
- [ ] Mobile-responsive design
- [ ] Multi-language support
- [ ] Real-time model retraining
- [ ] Feature engineering playground

---

## 📞 Support & Contact

**Project**: Job Change Prediction - Data Science Portfolio

**Author**: Data Science Portfolio Project

**Technologies**: Python, Scikit-learn, XGBoost, SHAP, Streamlit, Plotly

**Documentation**: See main `README.md` for project overview

---

## 📄 License

This project is part of a data science portfolio and is intended for educational and demonstration purposes.

---

**Last Updated**: November 23, 2025

**Version**: 2.0.0 (Complete Rewrite - Professional Multi-Page App)
