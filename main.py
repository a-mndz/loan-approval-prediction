"""
================================================================================
  LOAN APPROVAL PREDICTION SYSTEM — PHASE 4: FastAPI Backend
  Author  : AI Pair Programmer (Production-Level)
================================================================================

RUN:
  pip install fastapi uvicorn joblib scikit-learn xgboost imbalanced-learn
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload

ENDPOINTS:
  GET  /          → Health check + model metadata
  POST /predict   → Loan prediction (strict Pydantic validation)
  GET  /schema    → Full input schema with field descriptions
  GET  /docs      → Auto-generated Swagger UI
================================================================================
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator

# ─────────────────────────────────────────────────────────────────────────────
# 0. LOGGING
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("loan_api")

# ─────────────────────────────────────────────────────────────────────────────
# 1. CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
DECISION_THRESHOLD = 0.40       # Phase 2/3 validated optimal threshold

EDUCATION_ORDER = {
    "High School": 1, "Associate": 2, "Bachelor": 3,
    "Master": 4, "Doctorate": 5,
}
CREDIT_BUCKET_MAP = [
    (0,   580, 1),   # Very Poor
    (580, 669, 2),   # Fair
    (669, 739, 3),   # Good
    (739, 799, 4),   # Very Good
    (799, 851, 5),   # Exceptional
]
SCALE_COLS = [
    "person_age", "person_income", "person_emp_exp", "loan_amnt",
    "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length",
    "credit_score", "dti_ratio", "income_per_emp_year", "affordability_stress",
]

# ─────────────────────────────────────────────────────────────────────────────
# 2. MODEL REGISTRY (loaded once at startup via lifespan)
# ─────────────────────────────────────────────────────────────────────────────
class ModelRegistry:
    pipeline:    object = None
    scaler:      object = None
    winsor:      dict   = None
    impute:      dict   = None
    feat_cols:   list   = None
    metadata:    dict   = None
    loaded_at:   float  = None

registry = ModelRegistry()


def load_artifacts() -> None:
    """Load all serialized Phase 1–2 artifacts into the registry."""
    required = [
        "loan_model_pipeline.pkl",
        "standard_scaler.pkl",
        "winsor_bounds.pkl",
        "imputation_values.pkl",
        "model_metadata.pkl",
    ]
    for fname in required:
        path = ARTIFACTS_DIR / fname
        if not path.exists():
            raise FileNotFoundError(
                f"Required artifact missing: {path}\n"
                "Run phase1_preprocessing.py and phase2_training.py first."
            )

    registry.pipeline  = joblib.load(ARTIFACTS_DIR / "loan_model_pipeline.pkl")
    registry.scaler    = joblib.load(ARTIFACTS_DIR / "standard_scaler.pkl")
    registry.winsor    = joblib.load(ARTIFACTS_DIR / "winsor_bounds.pkl")
    registry.impute    = joblib.load(ARTIFACTS_DIR / "imputation_values.pkl")
    registry.metadata  = joblib.load(ARTIFACTS_DIR / "model_metadata.pkl")
    registry.feat_cols = registry.metadata["feature_columns"]
    registry.loaded_at = time.time()
    log.info("✅ All artifacts loaded successfully (%d features)", len(registry.feat_cols))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model at startup; release on shutdown."""
    log.info("Loading model artifacts from %s …", ARTIFACTS_DIR)
    try:
        load_artifacts()
    except Exception as exc:
        log.critical("FATAL: Could not load model artifacts: %s", exc)
        raise
    yield
    log.info("Shutting down Loan Approval API.")


# ─────────────────────────────────────────────────────────────────────────────
# 3. FASTAPI APP
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Loan Approval Prediction API",
    description=(
        "Production-grade XGBoost loan approval system.\n\n"
        "**Model**: XGBoost + SMOTE pipeline | **ROC-AUC**: 0.9723 | "
        "**Threshold**: 0.40 (Recall-optimized)\n\n"
        "All inputs are strictly validated via Pydantic v2 before reaching the model."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],     # Restrict to specific domains in production
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# 4. REQUEST / RESPONSE SCHEMAS (Pydantic v2, strict validation)
# ─────────────────────────────────────────────────────────────────────────────

class LoanApplicationInput(BaseModel):
    """
    Strictly validated input schema.
    Every field has domain-enforced bounds derived from Phase 1 analysis.
    """

    # ── Demographic ──────────────────────────────────────────────────────────
    person_age: int = Field(
        ..., ge=18, le=80,
        description="Applicant age in years. Must be between 18 and 80.",
        examples=[32],
    )
    person_gender: Literal["male", "female"] = Field(
        ...,
        description="Applicant gender.",
        examples=["male"],
    )
    person_education: Literal[
        "High School", "Associate", "Bachelor", "Master", "Doctorate"
    ] = Field(
        ...,
        description="Highest education level completed.",
        examples=["Bachelor"],
    )

    # ── Financial ────────────────────────────────────────────────────────────
    person_income: float = Field(
        ..., gt=0, le=1_000_000,
        description="Annual gross income in USD. Must be strictly positive.",
        examples=[75000],
    )
    person_emp_exp: int = Field(
        ..., ge=0, le=60,
        description="Years of employment experience (0–60).",
        examples=[8],
    )

    # ── Loan Details ─────────────────────────────────────────────────────────
    loan_amnt: float = Field(
        ..., gt=0, le=100_000,
        description="Requested loan amount in USD.",
        examples=[10000],
    )
    loan_intent: Literal[
        "PERSONAL", "EDUCATION", "MEDICAL", "VENTURE",
        "HOMEIMPROVEMENT", "DEBTCONSOLIDATION",
    ] = Field(
        ...,
        description="Purpose of the loan.",
        examples=["PERSONAL"],
    )
    loan_int_rate: float = Field(
        ..., ge=1.0, le=35.0,
        description="Annual interest rate as a percentage (1.0–35.0).",
        examples=[10.5],
    )
    loan_percent_income: float = Field(
        ..., ge=0.0, le=0.99,
        description=(
            "Loan amount as a fraction of annual income (0.0–0.99). "
            "E.g. 0.15 means loan is 15% of income."
        ),
        examples=[0.13],
    )

    # ── Credit Profile ───────────────────────────────────────────────────────
    cb_person_cred_hist_length: int = Field(
        ..., ge=0, le=50,
        description="Credit bureau history length in years.",
        examples=[6],
    )
    credit_score: int = Field(
        ..., ge=300, le=850,
        description="FICO credit score (300–850).",
        examples=[700],
    )
    previous_loan_defaults_on_file: Literal["Yes", "No"] = Field(
        ...,
        description="Whether applicant has previous loan defaults on record.",
        examples=["No"],
    )
    person_home_ownership: Literal["RENT", "MORTGAGE", "OWN", "OTHER"] = Field(
        ...,
        description="Current housing situation.",
        examples=["MORTGAGE"],
    )

    # ── Cross-field business logic validators ─────────────────────────────────
    @field_validator("person_emp_exp")
    @classmethod
    def emp_exp_not_exceed_working_life(cls, v: int, info) -> int:
        # This is a soft check — hard check was done in Phase 1
        # At inference time we cap rather than reject
        return min(v, 60)

    @model_validator(mode="after")
    def cross_field_validation(self) -> "LoanApplicationInput":
        """Enforce cross-field business rules."""
        # Rule 1: loan_percent_income must be consistent with loan_amnt/income
        calculated_lpi = self.loan_amnt / self.person_income
        if abs(calculated_lpi - self.loan_percent_income) > 0.15:
            # Auto-correct rather than reject (client may have rounded)
            object.__setattr__(
                self, "loan_percent_income", round(calculated_lpi, 4)
            )

        # Rule 2: emp_exp biologically cannot exceed age−18
        max_possible_exp = self.person_age - 18
        if self.person_emp_exp > max_possible_exp:
            object.__setattr__(self, "person_emp_exp", max_possible_exp)

        return self

    model_config = {"json_schema_extra": {
        "example": {
            "person_age": 32,
            "person_gender": "male",
            "person_education": "Bachelor",
            "person_income": 75000,
            "person_emp_exp": 8,
            "loan_amnt": 10000,
            "loan_intent": "PERSONAL",
            "loan_int_rate": 10.5,
            "loan_percent_income": 0.13,
            "cb_person_cred_hist_length": 6,
            "credit_score": 700,
            "previous_loan_defaults_on_file": "No",
            "person_home_ownership": "MORTGAGE",
        }
    }}


class PredictionOutput(BaseModel):
    decision:       str   = Field(..., description="'APPROVED' or 'REJECTED'")
    probability:    float = Field(..., description="Model's P(default) — higher = riskier")
    risk_band:      str   = Field(..., description="Human-readable risk tier")
    threshold_used: float = Field(..., description="Decision threshold applied")
    model_version:  str   = Field(..., description="Model artifact version identifier")
    latency_ms:     float = Field(..., description="End-to-end inference latency")


class HealthResponse(BaseModel):
    status:       str
    model_loaded: bool
    roc_auc:      Optional[float]
    pr_auc:       Optional[float]
    features:     int
    uptime_s:     float


# ─────────────────────────────────────────────────────────────────────────────
# 5. PREPROCESSING (mirrors Phase 1 exactly — single source of truth)
# ─────────────────────────────────────────────────────────────────────────────

def get_credit_bucket(score: float) -> int:
    for lo, hi, bucket in CREDIT_BUCKET_MAP:
        if lo <= score < hi:
            return bucket
    return 5  # Exceptional fallback


def preprocess_for_inference(raw: dict) -> pd.DataFrame:
    """
    Apply the exact same preprocessing pipeline as Phase 1 training.
    Order: impute → winsorize → derive features → encode → align columns → scale.
    """
    r = raw.copy()

    # 1. Impute nulls defensively (shouldn't happen given Pydantic, but guard anyway)
    for col, med in registry.impute["medians"].items():
        if r.get(col) is None or (isinstance(r.get(col), float) and np.isnan(r[col])):
            r[col] = med
    for col, mode in registry.impute["modes"].items():
        if r.get(col) is None:
            r[col] = mode

    # 2. Winsorize (clip to training bounds)
    for col, bounds in registry.winsor.items():
        if col in r:
            r[col] = float(np.clip(r[col], bounds["lower"], bounds["upper"]))

    # 3. Derived features
    r["dti_ratio"]            = r["loan_amnt"] / (r["person_income"] + 1)
    r["income_per_emp_year"]  = r["person_income"] / (r["person_emp_exp"] + 1)
    r["affordability_stress"] = r["loan_percent_income"] * r["loan_int_rate"]

    # 4. Binary encode
    r["previous_loan_defaults_on_file"] = (
        1 if str(r.get("previous_loan_defaults_on_file", "No")).lower() in ("yes", "1") else 0
    )
    r["person_gender"] = 1 if str(r.get("person_gender", "male")).lower() == "male" else 0

    # 5. Ordinal encode
    r["person_education"] = EDUCATION_ORDER.get(r.get("person_education", "Bachelor"), 3)
    r["credit_bucket"]    = get_credit_bucket(r["credit_score"])

    # 6. OHE: home ownership
    ownership = str(r.get("person_home_ownership", "")).upper()
    for opt in ("MORTGAGE", "OTHER", "OWN", "RENT"):
        r[f"person_home_ownership_{opt}"] = 1 if ownership == opt else 0

    # 7. OHE: loan intent
    intent = str(r.get("loan_intent", "")).upper().replace(" ", "")
    for opt in ("DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT",
                "MEDICAL", "PERSONAL", "VENTURE"):
        r[f"loan_intent_{opt}"] = 1 if intent == opt else 0

    # 8. Align to training feature columns (exact order + completeness)
    df = pd.DataFrame([r])
    for col in registry.feat_cols:
        if col not in df.columns:
            df[col] = 0
    df = df[registry.feat_cols]

    # 9. Scale (apply training scaler — no fitting)
    df[SCALE_COLS] = registry.scaler.transform(df[SCALE_COLS])

    return df


def risk_band(prob: float) -> str:
    if prob < 0.15:   return "Very Low Risk"
    if prob < 0.30:   return "Low Risk"
    if prob < 0.45:   return "Moderate Risk"
    if prob < 0.65:   return "High Risk"
    return "Very High Risk"


# ─────────────────────────────────────────────────────────────────────────────
# 6. ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Frontend"], include_in_schema=False)
async def serve_frontend():
    """Serve the loan prediction frontend UI."""
    html_path = Path(__file__).parent / "index.html"
    if not html_path.exists():
        raise HTTPException(
            status_code=404,
            detail="index.html not found. Place it next to main.py.",
        )
    return FileResponse(html_path, media_type="text/html")


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """System health check and model status."""
    if registry.pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Server is still initializing.",
        )
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        roc_auc=registry.metadata.get("test_roc_auc"),
        pr_auc=registry.metadata.get("test_pr_auc"),
        features=len(registry.feat_cols),
        uptime_s=round(time.time() - registry.loaded_at, 2),
    )


@app.post(
    "/predict",
    response_model=PredictionOutput,
    status_code=status.HTTP_200_OK,
    tags=["Prediction"],
    summary="Predict loan approval",
)
async def predict(request: Request, payload: LoanApplicationInput):
    """
    Submit a loan application for approval prediction.

    Returns the model's decision (APPROVED/REJECTED), default probability,
    risk band, and inference metadata.

    All fields are strictly validated before reaching the model.
    Cross-field inconsistencies (e.g. loan_percent_income vs loan_amnt/income)
    are auto-corrected with a tolerance of ±15%.
    """
    t_start = time.perf_counter()

    if registry.pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Try again in a few seconds.",
        )

    try:
        raw = payload.model_dump()
        df  = preprocess_for_inference(raw)
        prob = float(registry.pipeline.predict_proba(df)[0][1])
    except Exception as exc:
        log.exception("Inference error for request from %s", request.client.host)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {exc}",
        )

    label    = int(prob >= DECISION_THRESHOLD)
    decision = "REJECTED" if label == 1 else "APPROVED"
    latency  = round((time.perf_counter() - t_start) * 1000, 2)

    log.info(
        "PREDICTION | age=%d income=%.0f credit=%d lpi=%.2f → %s (p=%.4f) [%.1f ms]",
        payload.person_age, payload.person_income,
        payload.credit_score, payload.loan_percent_income,
        decision, prob, latency,
    )

    return PredictionOutput(
        decision=decision,
        probability=round(prob, 4),
        risk_band=risk_band(prob),
        threshold_used=DECISION_THRESHOLD,
        model_version="xgboost_v1_roc0.9723",
        latency_ms=latency,
    )


@app.get("/schema", tags=["Schema"])
async def get_schema():
    """Return the full JSON schema for the prediction input."""
    return LoanApplicationInput.model_json_schema()


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc):
    """Return structured, human-readable validation errors."""
    errors = []
    for e in exc.errors():
        field = " → ".join(str(x) for x in e["loc"] if x != "body")
        errors.append({
            "field":   field,
            "message": e["msg"],
            "type":    e["type"],
            "input":   str(e.get("input", ""))[:100],
        })
    return JSONResponse(
        status_code=422,
        content={
            "error": "Validation failed",
            "detail": errors,
            "hint": "Check field types, ranges, and allowed values. See /schema for the full spec.",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# 7. ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
