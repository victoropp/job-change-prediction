# Deployment Guide

## 🚀 Streamlit Cloud Deployment

### Prerequisites
1. GitHub account
2. Streamlit Cloud account (free at [share.streamlit.io](https://share.streamlit.io))

### Steps

#### 1. Initialize Git Repository (if not already done)
```bash
cd "C:\Users\victo\Documents\Data_Science_Projects\Data Science Portfolio Projects\projects\job_change_prediction"
git init
git add .
git commit -m "Initial commit: Job Change Prediction with cost optimization"
```

#### 2. Create GitHub Repository
1. Go to [github.com](https://github.com) and create a new repository
2. Name it: `job-change-prediction` or `hr-analytics-ml`
3. Don't initialize with README (we already have one)

#### 3. Push to GitHub
```bash
git remote add origin https://github.com/YOUR_USERNAME/job-change-prediction.git
git branch -M main
git push -u origin main
```

#### 4. Deploy on Streamlit Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Click "New app"
3. Select your repository: `YOUR_USERNAME/job-change-prediction`
4. Main file path: `Home.py`
5. Click "Deploy"

### Important Notes

**Model Artifacts**: The `models/` directory is gitignored. You have two options:

**Option 1: Train on First Run** (Recommended for demo)
- Remove `models/` from `.gitignore`
- Commit the trained model files
- App will load pre-trained models

**Option 2: Train on Streamlit Cloud**
- Keep models gitignored
- Add initialization code to train models if not found
- First deployment will take longer

**For Option 1** (recommended):
```bash
# Edit .gitignore and remove these lines:
# models/*.joblib
# models/*.json
# models/*.txt

# Then commit the models
git add models/
git commit -m "Add trained model artifacts"
git push
```

## 🐳 Docker Deployment (Optional)

### Create Dockerfile
```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Build and Run
```bash
docker build -t job-change-prediction .
docker run -p 8501:8501 job-change-prediction
```

## 🔧 FastAPI Deployment

### For Heroku
1. Create `Procfile`:
```
web: uvicorn deployment.api:app --host 0.0.0.0 --port $PORT
```

2. Deploy:
```bash
heroku create your-app-name
git push heroku main
```

### For AWS/GCP/Azure
Use the provided `deployment/api.py` with your preferred cloud service's Python runtime.

## ✅ Pre-Deployment Checklist

- [x] Threshold Tuner removed
- [x] README updated with 6 models
- [x] All metrics reflect LightGBM as best model
- [x] .gitignore configured
- [x] requirements.txt includes all dependencies
- [x] Streamlit runtime.txt created
- [ ] Decide on model artifact strategy (Option 1 or 2)
- [ ] Test app locally: `streamlit run Home.py`
- [ ] Create GitHub repository
- [ ] Push to GitHub
- [ ] Deploy on Streamlit Cloud

## 🎯 Post-Deployment

After deployment, your app will be available at:
`https://YOUR_USERNAME-job-change-prediction-main-home-HASH.streamlit.app`

Share this link on:
- LinkedIn
- Portfolio website
- Resume
- GitHub README

## 🐛 Troubleshooting

**Issue**: Models not loading
- **Solution**: Ensure model files are committed or train on first run

**Issue**: Missing dependencies
- **Solution**: Verify all packages in `requirements.txt`

**Issue**: Page not found
- **Solution**: Check `Home.py` is in root directory

**Issue**: Slow loading
- **Solution**: Model training takes time; use pre-trained models (Option 1)
