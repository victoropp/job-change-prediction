# Job Change Prediction - Implementation Plan

## Objective
Build an end-to-end machine learning pipeline that predicts whether a data professional is likely to seek a new job, using the Kaggle HR Analytics dataset (19,158 rows, 14 columns, 25% positive class).

## Dataset Notes
- Files: `aug_train.csv`, `aug_test.csv`, `sample_submission.csv`
- Target: `target` (1 = will look for new job)
- Missingness: up to 32% on `company_type` and `company_size`; moderate on `gender` and `major_discipline`
- Imbalance: 75% negative, 25% positive
- Mix of categorical and ordinal text fields (`experience`, `company_size`, `last_new_job`)

## Architecture
1. **Data Ingestion**  
   - Load raw CSVs from `data/raw/` via `src/data_loader.py`
   - Persist cleaned datasets to `data/processed/` when needed
2. **Feature Engineering & Preprocessing**  
   - Convert ordinal strings to numeric (`experience_years`, `company_size_bucket`, `last_new_job_int`)  
   - Drop identifiers (`enrollee_id`)  
   - ColumnTransformer with median imputation + scaling for numeric, most-frequent imputation + one-hot for categoricals
3. **Modeling & Evaluation**  
   - Candidates: Logistic Regression (balanced), Random Forest, Gradient Boosting, XGBoost  
   - Stratified train/validation split; ROC-AUC primary, F1 secondary  
   - Save best pipeline to `models/best_model.joblib` and metrics to JSON + text report
4. **Inference & Deployment**  
   - CLI for predictions on raw CSVs (`src/predict.py`)  
   - FastAPI service in `deployment/api.py` loading the persisted pipeline  
   - Store prediction outputs in `data/processed/`
5. **Reproducibility & Testing**  
   - Configuration centralized in `src/config.py`  
   - Lightweight unit tests for preprocessing to guard mappings  
   - `requirements.txt` for environment reproduction

## Milestones
1) Stand up project structure and copy dataset (done)  
2) Implement preprocessing, modeling, training CLI  
3) Add inference tools and FastAPI endpoint  
4) Document workflow (README) and usage steps  
5) Optional: add notebook-driven EDA and hyperparameter tuning
