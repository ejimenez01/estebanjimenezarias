"""
app/main.py
FastAPI application — phishing email detection API.

Endpoints:
  GET  /health          → liveness check
  POST /predict         → classify email + optional LLM explanation
  GET  /docs            → auto-generated Swagger UI
"""

import os
import sys
import re
import numpy as np
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Allow running from project root or app/ directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

from src.features import build_feature_matrix, extract_structural_features
from app.schemas import EmailRequest, PredictionResponse, HealthResponse

# ---------------------------------------------------------------------------
# App init
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Phishing Email Detection API",
    description=(
        "AI-powered phishing email classifier combining classical ML "
        "with LLM-generated explanations. Built by Esteban Jimenez Arias."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Model loading (once at startup)
# ---------------------------------------------------------------------------

MODELS_DIR = os.getenv("MODELS_DIR", "models")

_model      = None
_vectorizer = None
_model_name = "unknown"


def load_artifacts():
    global _model, _vectorizer, _model_name
    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    vec_path   = os.path.join(MODELS_DIR, "vectorizer.joblib")
    meta_path  = os.path.join(MODELS_DIR, "model_meta.joblib")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run `python src/train.py` first."
        )

    _model      = joblib.load(model_path)
    _vectorizer = joblib.load(vec_path)
    meta        = joblib.load(meta_path) if os.path.exists(meta_path) else {}
    _model_name = meta.get("name", "unknown")
    print(f"Model loaded: {_model_name}")


@app.on_event("startup")
async def startup_event():
    load_artifacts()


# ---------------------------------------------------------------------------
# Helper: top indicators
# ---------------------------------------------------------------------------

def get_top_indicators(email_text: str, n: int = 6) -> list[str]:
    """
    Return the top N TF-IDF terms most associated with phishing in this email.
    Works for linear models (LR, SVM) with coef_ attribute.
    Falls back to high-frequency terms for tree models.
    """
    if _vectorizer is None:
        return []

    try:
        # For models with coefficients (Logistic Regression, Linear SVM)
        if hasattr(_model, "coef_"):
            feature_names = _vectorizer.get_feature_names_out()
            # Structural feature names (appended after TF-IDF)
            structural_names = [
                "url_count", "has_urgency", "has_action_words",
                "exclamation_count", "caps_ratio", "link_mismatch",
                "dollar_sign", "has_attachment_ref", "reply_to_mismatch",
            ]
            all_names = list(feature_names) + structural_names
            coef = _model.coef_[0] if _model.coef_.ndim > 1 else _model.coef_

            # Score each word present in the email
            from src.features import clean_text
            cleaned = clean_text(email_text)
            words_in_email = set(cleaned.split())
            phishing_coef  = {
                name: c for name, c in zip(all_names, coef)
                if name in words_in_email and c > 0
            }
            top = sorted(phishing_coef, key=phishing_coef.get, reverse=True)[:n]
            return top

        # Fallback: just return high-frequency words in the email
        from src.features import clean_text
        cleaned = clean_text(email_text)
        words   = cleaned.split()
        freq    = {}
        for w in words:
            freq[w] = freq.get(w, 0) + 1
        return sorted(freq, key=freq.get, reverse=True)[:n]

    except Exception:
        return []


# ---------------------------------------------------------------------------
# Helper: LLM explanation (Phase 3)
# ---------------------------------------------------------------------------

async def get_llm_explanation(
    email_text: str,
    label: str,
    confidence: float,
    indicators: list[str],
    structural: dict,
) -> str:
    """
    Call Claude to generate a plain-English explanation of the prediction.
    Requires ANTHROPIC_API_KEY environment variable.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return "LLM explanation unavailable — set ANTHROPIC_API_KEY environment variable."

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)

        prompt = f"""You are a cybersecurity analyst explaining a machine learning model's decision.

Email classification result:
- Label: {label}
- Confidence: {confidence:.0%}
- Top linguistic indicators: {', '.join(indicators) if indicators else 'none'}
- Structural flags: {structural}

Email text (first 800 chars):
\"\"\"
{email_text[:800]}
\"\"\"

Write a concise 2–4 sentence explanation for a non-technical user explaining:
1. Why the email was classified as {label}
2. The specific red flags (or absence of them) that led to this conclusion
3. What the user should do next

Be specific, direct, and avoid jargon. Do not repeat the label or confidence verbatim."""

        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text.strip()

    except Exception as e:
        return f"Explanation unavailable: {str(e)}"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model_loaded=_model is not None,
        model_name=_model_name,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: EmailRequest):
    if _model is None or _vectorizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Retry in a moment.")

    # Build features from the single email
    df_single = pd.DataFrame({"Email Text": [request.email_text]})
    X, _      = build_feature_matrix(df_single, vectorizer=_vectorizer, fit=False)

    # Predict
    raw_pred  = _model.predict(X)[0]
    is_phish  = bool(raw_pred == 1)
    label     = "Phishing Email" if is_phish else "Safe Email"

    # Confidence — use predict_proba if available, else decision function
    confidence = 0.0
    if hasattr(_model, "predict_proba"):
        proba      = _model.predict_proba(X)[0]
        confidence = float(proba[1] if is_phish else proba[0])
    elif hasattr(_model, "decision_function"):
        score = float(_model.decision_function(X)[0])
        # Sigmoid approximation for SVM
        confidence = 1 / (1 + np.exp(-score))
        if not is_phish:
            confidence = 1 - confidence

    # Structural flags for response
    structural_df    = extract_structural_features(df_single)
    structural_flags = structural_df.iloc[0].astype(int).to_dict()

    # Top indicators
    indicators = get_top_indicators(request.email_text)

    # LLM explanation
    explanation = None
    if request.include_explanation:
        explanation = await get_llm_explanation(
            request.email_text, label, confidence, indicators, structural_flags
        )

    # Log prediction (Phase 4 monitoring hook)
    _log_prediction(label, confidence, structural_flags)

    return PredictionResponse(
        label=label,
        confidence=round(confidence, 4),
        is_phishing=is_phish,
        top_indicators=indicators,
        structural_flags=structural_flags,
        explanation=explanation,
        model_name=_model_name,
    )


# ---------------------------------------------------------------------------
# Monitoring hook (Phase 4)
# ---------------------------------------------------------------------------

_prediction_log: list[dict] = []

def _log_prediction(label: str, confidence: float, structural: dict):
    """In-memory log — persisted to disk by monitoring/drift.py."""
    entry = {
        "label":      label,
        "confidence": confidence,
        **structural,
    }
    _prediction_log.append(entry)


def get_prediction_log() -> list[dict]:
    return _prediction_log
