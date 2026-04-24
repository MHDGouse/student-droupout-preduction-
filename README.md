# 🎓 Student Dropout Prediction

A full-stack machine learning application that predicts student dropout risk using demographic, socioeconomic, and academic data.

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Frontend-Next.js-000000?logo=nextdotjs)](https://nextjs.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python)](https://python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📁 Project Structure

```
student-dropout-prediction/
├── backend/                  # FastAPI REST API
│   ├── main.py               # App entry point & API routes
│   ├── schemas.py            # Pydantic request/response models
│   ├── requirements.txt      # Python dependencies
│   ├── .env.example          # Environment variable template
│   └── model/
│       ├── train.py          # Model training pipeline
│       ├── predict.py        # Inference helpers
│       └── artifacts/        # Saved model files (not in Git)
│           ├── rf_model.pkl
│           ├── scaler.pkl
│           └── model_meta.json
│
├── frontend/                 # Next.js 14 dashboard
│   ├── app/                  # App router pages
│   ├── components/           # Reusable UI components
│   ├── lib/                  # API client & utilities
│   ├── public/               # Static assets
│   ├── .env.example          # Environment variable template
│   └── package.json
│
├── data/                     # Dataset directory (CSVs not in Git)
│   └── .gitkeep
│
├── .gitignore
├── .gitattributes
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

| Tool | Version |
|------|---------|
| Python | ≥ 3.10 |
| Node.js | ≥ 18 |
| npm | ≥ 9 |

---

### 🔧 Backend Setup

```bash
# 1. Navigate to backend
cd backend

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env with your settings

# 5. Train the model (generates artifacts/)
python -m model.train

# 6. Start the API server
uvicorn main:app --reload --port 8000
```

API docs available at:
- **Swagger UI** → http://localhost:8000/docs
- **ReDoc** → http://localhost:8000/redoc

---

### 🎨 Frontend Setup

```bash
# 1. Navigate to frontend
cd frontend

# 2. Install dependencies
npm install

# 3. Configure environment variables
cp .env.example .env.local
# Edit .env.local — set NEXT_PUBLIC_API_URL=http://localhost:8000

# 4. Start the development server
npm run dev
```

Frontend available at → http://localhost:3000

---

## 🤖 Machine Learning Models

The pipeline trains and evaluates multiple models, selecting the best performer:

| Category | Models |
|----------|--------|
| **Classical ML** | Logistic Regression, K-NN, Decision Tree, Random Forest, SVM |
| **Deep Learning** | 2-layer NN, 3-layer NN, 5-layer NN w/ Dropout, CNN |

**Primary model**: Random Forest with SMOTE oversampling for class imbalance.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service health check |
| `GET` | `/model/info` | Model metadata & feature list |
| `GET` | `/model/importances` | Feature importance rankings |
| `POST` | `/predict` | Single student prediction (JSON) |
| `POST` | `/predict/batch` | Batch prediction via CSV upload |

---

## 📊 Dataset

- **Source**: [Kaggle — Higher Education Predictors of Student Retention](https://www.kaggle.com/datasets/thedevastator/higher-education-predictors-of-student-retention)
- **Size**: 4,424 students × 37 attributes
- **Target classes**: `Dropout`, `Enrolled`, `Graduate`

> ⚠️ The dataset CSV is excluded from this repository due to size. Download it from Kaggle and place it in the `data/` directory.

---

## 🗂️ Environment Variables

### Backend (`backend/.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `APP_ENV` | `development` | Runtime environment |
| `HOST` | `0.0.0.0` | Server host |
| `PORT` | `8000` | Server port |
| `ALLOWED_ORIGINS` | `http://localhost:3000` | CORS allowed origins |

### Frontend (`frontend/.env.local`)

| Variable | Description |
|----------|-------------|
| `NEXT_PUBLIC_API_URL` | Backend API base URL |

---

## 📜 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
