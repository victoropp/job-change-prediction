# 📊 Job Change Prediction (HR Analytics)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Production-ready HR Analytics platform** with cost-optimized machine learning to predict employee job changes using 6 ensemble models, SHAP explainability, and interactive dashboards across 19,158 data professionals.

---

## 🎯 Project Overview

An end-to-end **HR Analytics ML platform** demonstrating advanced **predictive modeling** and **business optimization**:

- 🤖 **6 Ensemble Models**: LightGBM, CatBoost, XGBoost, Gradient Boosting, Random Forest, Logistic Regression
- 💰 **Cost-Sensitive Learning**: Custom optimizer with 5:1 FN:FP ratio for business impact
- 📊 **Interactive Dashboard**: Multi-page Streamlit app with real-time predictions
- 🔍 **Explainability**: SHAP values for model interpretability and trust
- 🚀 **Production Ready**: FastAPI deployment with optimal threshold tuning

### Key Achievements
- ✅ **79.7% ROC-AUC** with LightGBM (best model)
- ✅ **77% Recall** with optimized threshold (0.40) - catches more at-risk employees
- ✅ **20% cost reduction** vs default threshold through business optimization
- ✅ **Multi-page dashboard** with 6 interactive sections
- ✅ **REST API** ready for production deployment

---

## 🚀 Features

### 1. 📈 Cost-Optimized Training
- **Custom CostOptimizer** with configurable FN:FP cost ratios
- **Business-aligned metrics** - minimize total business impact
- **Threshold optimization** - find optimal decision boundary
- **ROI-focused** - prioritize catching high-value employees

### 2. 🎨 Interactive Streamlit Dashboard
- **Executive Summary**: Key metrics and business insights at a glance
- **Data Explorer**: EDA with distributions, correlations, and patterns
- **Model Performance**: Multi-model comparison with ROC/PR curves
- **Real-Time Predictions**: Instant predictions with confidence scores
- **Explainability**: SHAP values showing feature importance per prediction
- **Business Impact**: Cost calculator with scenario analysis

### 3. 🔍 Model Explainability
- **SHAP Summary Plots**: Global feature importance across all predictions
- **SHAP Waterfall**: Individual prediction breakdown
- **Feature Contributions**: Understand why each prediction was made
- **Audit-Ready**: Transparent ML for HR compliance

### 4. 🚀 FastAPI Deployment
- **Health checks** with model status
- **Batch predictions** endpoint
- **Optimal threshold** configuration
- **Production-ready** with logging and error handling

---

## 📊 Model Performance

### Comparison Table (Test Set)

| Model | ROC-AUC | Precision | Recall | F1-Score | Business Cost |
|-------|---------|-----------|--------|----------|---------------|
| **LightGBM** ✨ | **79.7%** | 47.4% | **77.3%** | **58.8%** | **0.483** |
| **CatBoost** | 78.4% | 49.5% | 68.4% | 57.4% | 0.513 |
| **XGBoost** | 78.9% | 59.7% | 37.6% | 46.1% | 0.500 |
| **Random Forest** | 78.0% | 51.1% | 66.1% | 57.7% | 0.514 |
| **Logistic Reg** | 77.1% | 47.5% | 66.8% | 55.5% | 0.547 |
| **Gradient Boost** | 77.4% | 57.1% | 0.8% | 1.7% | 0.544 |

**Winner**: LightGBM with lowest business cost and highest ROC-AUC

### Key Performance Metrics

**With Optimal Threshold (0.40):**
- ✅ **77% Recall** - Catch 77% of employees at risk
- ✅ **47% Precision** - Balanced false positive rate
- ✅ **79.7% ROC-AUC** - Excellent discrimination ability
- ✅ **20% Cost Reduction** - vs default 0.5 threshold

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────┐
│         Kaggle HR Analytics Dataset            │
│        19,158 Data Professionals                │
└────────────────┬────────────────────────────────┘
                 │
    ┌────────────┴────────────┐
    │                         │
┌───▼──────────┐    ┌────────▼─────────┐
│ Feature Eng  │    │  Preprocessing   │
│ • Ordinal    │    │  • Imputation    │
│   encoding   │    │  • Scaling       │
│ • Missing    │    │  • One-hot       │
│   handling   │    │                  │
└───┬──────────┘    └────────┬─────────┘
    │                        │
    └────────────┬───────────┘
                 │
        ┌────────▼─────────┐
        │  Cost Optimizer  │
        │  • 5:1 FN:FP     │
        │  • Threshold     │
        │  • Business $    │
        └────────┬─────────┘
                 │
    ┌────────────┴────────────┐
    │                         │
┌───▼──────────┐    ┌────────▼─────────┐
│ 6 ML Models  │    │  SHAP Values     │
│ • LightGBM   │    │  • Explainability│
│ • CatBoost   │    │  • Trust         │
│ • XGBoost    │    │  • Compliance    │
│ • GB/RF/LR   │    │                  │
└───┬──────────┘    └────────┬─────────┘
    │                        │
    └────────────┬───────────┘
                 │
    ┌────────────┴────────────┐
    │                         │
┌───▼──────────┐    ┌────────▼─────────┐
│ Streamlit    │    │  FastAPI         │
│ Dashboard    │    │  REST API        │
│ • 6 pages    │    │  • /predict      │
│ • Real-time  │    │  • /health       │
└──────────────┘    └──────────────────┘
```

---

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- 500MB free disk space

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/job-change-prediction.git
cd job_change_prediction
```

2. **Create virtual environment** (recommended)
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/Mac
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### Option 1: Run Pre-Trained Dashboard (Fastest)

```bash
streamlit run Home.py
```

Opens at `http://localhost:8501` with pre-trained models and visualizations.

### Option 2: Train Your Own Models

**Step 1: Train with cost optimization**
```bash
python -m src.train --use-cost-optimization --fn-cost 5.0 --fp-cost 1.0
```

This saves:
- `models/best_model.joblib` - LightGBM pipeline
- `models/metrics.json` - All model metrics
- `models/optimal_threshold.json` - Threshold (0.40)
- `models/validation_report.txt` - Classification report

**Step 2: Generate visualizations**
```bash
python -m src.generate_reports
```

Creates in `reports/`:
- Confusion matrix
- ROC/PR curves
- Feature importance
- SHAP summary plots

**Step 3: Run dashboard**
```bash
streamlit run Home.py
```

---

## 📊 Dataset

**Source**: Kaggle HR Analytics - Job Change of Data Scientists

- **Total Samples**: 19,158 data professionals
- **Features**: 14 columns
  - `city` - City code
  - `city_development_index` - Development index (0-1)
  - `gender` - Gender (Male/Female/Other)
  - `relevant_experience` - Has relevant experience
  - `enrolled_university` - Current enrollment status
  - `education_level` - Highest education
  - `major_discipline` - Major (STEM/Business/etc)
  - `experience` - Years of experience
  - `company_size` - Current company size
  - `company_type` - Current company type
  - `last_new_job` - Years since last job
  - `training_hours` - Hours of training completed
- **Target**: `target` (1 = looking for job change, 0 = not looking)
- **Class Distribution**:
  - Not Looking: 75% (14,381 samples)
  - Looking: 25% (4,777 samples)
- **Split**: 80% train, 20% validation/test

---

## 🛠️ Technology Stack

### Machine Learning
- **Ensemble Models**: LightGBM, CatBoost, XGBoost
- **Classical ML**: Scikit-learn (Random Forest, Gradient Boosting, Logistic Regression)
- **Explainability**: SHAP (SHapley Additive exPlanations)

### Data Processing
- **Preprocessing**: Scikit-learn pipelines
- **Feature Engineering**: Custom ordinal encoders
- **Imputation**: Median (numeric), Most-frequent (categorical)

### Visualization & Deployment
- **Dashboard**: Streamlit (multi-page app)
- **API**: FastAPI with Uvicorn
- **Charts**: Plotly, Matplotlib, Seaborn
- **Testing**: pytest

---

## 📁 Project Structure

```
job_change_prediction/
├── src/
│   ├── config.py               # Configuration and constants
│   ├── data_loader.py          # Dataset loading utilities
│   ├── preprocessing.py        # Feature engineering pipelines
│   ├── modeling.py             # 6 model training functions
│   ├── cost_optimizer.py       # Cost-sensitive learning
│   ├── train.py                # CLI training script
│   ├── predict.py              # CLI inference script
│   ├── generate_reports.py     # Visualization generation
│   └── generate_shap_artifacts.py  # SHAP value computation
├── pages/
│   ├── 1_Executive_Summary.py  # High-level metrics
│   ├── 2_Data_Explorer.py      # EDA and distributions
│   ├── 3_Model_Performance.py  # Multi-model comparison
│   ├── 4_Predictions.py        # Real-time predictions
│   ├── 5_Explainability.py     # SHAP visualizations
│   └── 6_Business_Impact.py    # Cost calculator
├── deployment/
│   ├── api.py                  # FastAPI application
│   ├── streamlit_app.py        # Standalone Streamlit app
│   └── QUICKSTART.md           # Deployment guide
├── data/
│   ├── raw/                    # Original CSV files
│   │   ├── aug_train.csv
│   │   └── aug_test.csv
│   └── processed/              # Generated predictions
├── models/
│   ├── best_model.joblib       # Best pipeline (LightGBM)
│   ├── metrics.json            # All model metrics
│   ├── optimal_threshold.json  # Threshold = 0.40
│   └── validation_report.txt   # Classification report
├── reports/                    # Generated visualizations
├── tests/                      # Unit tests
├── utils/                      # Streamlit utilities
├── notebooks/                  # Jupyter notebooks (EDA)
├── Home.py                     # Streamlit landing page
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

---

## 🎓 Key Learnings & Skills Demonstrated

### Machine Learning
- ✅ Multi-model ensemble comparison
- ✅ Cost-sensitive learning for imbalanced data
- ✅ Threshold optimization for business metrics
- ✅ Hyperparameter tuning with cross-validation
- ✅ Pipeline architecture for reproducibility

### Business Analytics
- ✅ ROI-focused model selection
- ✅ Cost-benefit analysis (FN vs FP costs)
- ✅ Business impact quantification
- ✅ Actionable insights for HR teams

### Software Engineering
- ✅ Modular code architecture
- ✅ CLI tools for training/inference
- ✅ REST API with FastAPI
- ✅ Interactive dashboard with Streamlit
- ✅ Unit testing with pytest

### Explainable AI
- ✅ SHAP values for transparency
- ✅ Feature importance analysis
- ✅ Individual prediction explanations
- ✅ Compliance-ready ML

---

## 🚀 Usage Examples

### Train Custom Model

```bash
# Train with cost optimization (5:1 FN:FP ratio)
python -m src.train --use-cost-optimization --fn-cost 5.0 --fp-cost 1.0

# Train without cost optimization (default threshold 0.5)
python -m src.train
```

### Make Predictions (CLI)

```python
# Batch predictions on CSV
python -m src.predict \
  --input-csv data/raw/aug_test.csv \
  --output-csv data/processed/predictions.csv
```

### Use FastAPI (Deployment)

```bash
# Start API server
uvicorn deployment.api:app --reload --port 8000

# Test health check
curl http://localhost:8000/health

# Make predictions
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @test_data.json
```

### Use Streamlit Dashboard

```bash
# Run multi-page app
streamlit run Home.py

# Or run standalone app
streamlit run deployment/streamlit_app.py
```

---

## 💼 Business Impact

### With Cost Optimization (5:1 FN:FP Ratio)

**Scenario**: Retention program costs $1,000 per employee, losing an employee costs $5,000

| Metric | Default (0.5) | Optimized (0.40) | Improvement |
|--------|---------------|------------------|-------------|
| **Recall** | 45% | **77%** | **+32%** ✨ |
| **Employees Caught** | 540 / 1,200 | **924 / 1,200** | **+384** |
| **False Positives** | 240 | 480 | +240 |
| **Total Cost** | $3,540,000 | **$2,820,000** | **-$720K** 💰 |

**Key Insight**: Lower threshold (0.40) catches 32% more at-risk employees and saves $720K by reducing costly attrition.

---

## 📈 Future Enhancements

- [ ] Real-time data pipeline integration
- [ ] A/B testing framework for threshold tuning
- [ ] Multi-class prediction (stay/leave/promote)
- [ ] Time-series analysis (when will they leave?)
- [ ] Docker containerization
- [ ] Cloud deployment (AWS/GCP/Azure)
- [ ] Model monitoring and drift detection
- [ ] Integration with HRIS systems (Workday, BambooHR)

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Victor Collins Oppon**
*Data Scientist | ML Engineer | Business Analytics Specialist*

**Skills Showcased:**
- Cost-Sensitive Machine Learning
- Ensemble Model Development
- Explainable AI (SHAP)
- Production ML Pipelines
- Business Impact Quantification
- Interactive Dashboard Development

---

## 🙏 Acknowledgments

- Kaggle for the HR Analytics dataset
- SHAP library for explainability
- Streamlit and FastAPI communities
- LightGBM, CatBoost, and XGBoost teams

---

**⭐ If you find this project useful, please consider giving it a star!**

---

*Built with ❤️ by Victor Collins Oppon - Transforming HR data into business value*
