# Loan Approval Prediction System

## Overview
This project is a production-grade Loan Approval Prediction System that leverages an XGBoost machine learning model to evaluate loan applications and predict the likelihood of default. It consists of a FastAPI backend to serve model predictions and validate inputs, alongside a frontend UI (`index.html`) for user interaction.

The model is highly optimized for recall and uses a meticulously designed preprocessing pipeline including missing value imputation, winsorization, synthetic feature engineering (like debt-to-income ratio), and strict Pydantic data validation.

## Architecture & How It Works

1. **Machine Learning Model (XGBoost):**
   - The core prediction model is built using XGBoost, paired with SMOTE for handling class imbalance.
   - Evaluated to have a high ROC-AUC (~0.9723).
   - Optimized with a strict decision threshold of 0.40 to balance risk.
   - The training and experimentation were done in Jupyter notebooks (`loan4 (2).ipynb`, `loan_experiment.ipynb`), and the final artifacts are saved in the `artifacts/` directory.

2. **Backend (FastAPI):**
   - The REST API is built with **FastAPI**.
   - Handles data preprocessing identically to the training phase (single source of truth).
   - **Pydantic v2** is used to strictly enforce input schemas, data types, and logical constraints (e.g., employment experience cannot biologically exceed age minus 18).
   - Dynamically loads serialized model artifacts (`joblib`) into a memory registry at startup for fast, low-latency inferences.

3. **Frontend (HTML/JS/CSS):**
   - A responsive frontend is provided via `index.html`.
   - Served directly from the root endpoint (`/`) of the FastAPI application.
   - Allows users to seamlessly input their financial and demographic details to get an instant loan approval or rejection decision.

## Dependencies

To run the project, you need Python installed along with the following primary dependencies:

- `fastapi`
- `uvicorn`
- `pydantic`
- `joblib`
- `scikit-learn`
- `xgboost`
- `imbalanced-learn`
- `pandas`
- `numpy`

## Project Structure
```text
loan_pred/
├── main.py                  # Main FastAPI application and inference logic
├── index.html               # Frontend UI served by the API
├── artifacts/               # Serialized model artifacts (pipeline, scaler, bounds, etc.)
├── loan4 (2).ipynb          # Jupyter notebook containing data exploration and model training
├── loan_experiment.ipynb    # Jupyter notebook for advanced experiments and stress testing
└── venv/                    # Python virtual environment
```

## How to Run

1. **Install Dependencies:**
   Make sure you are in your virtual environment (`venv`), then run:
   ```bash
   pip install fastapi uvicorn pydantic joblib scikit-learn xgboost imbalanced-learn pandas numpy
   ```

2. **Start the API Server:**
   Launch the FastAPI application using Uvicorn:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

3. **Access the Application:**
   - **Frontend UI:** Open your browser and go to `http://localhost:8000/` to access the interactive web application.
   - **Interactive API Docs:** Go to `http://localhost:8000/docs` to see the auto-generated Swagger UI for endpoint testing.

## API Endpoints

- `GET /`: Serves the `index.html` frontend UI.
- `GET /health`: Health check endpoint. Returns the server status, loaded model metrics, and system uptime.
- `POST /predict`: The core inference endpoint. Accepts strict JSON payloads of loan applications and returns a decision (`APPROVED` or `REJECTED`), default probability, risk band, and latency.
- `GET /schema`: Returns the full JSON schema for the prediction input expected by the `/predict` endpoint.
- `GET /docs`: Auto-generated Swagger documentation.
