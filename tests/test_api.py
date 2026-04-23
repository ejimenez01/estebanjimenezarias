"""
tests/test_api.py
Integration tests for the FastAPI prediction endpoint.
Run: pytest tests/test_api.py -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from fastapi.testclient import TestClient

# Only run if model exists
MODEL_PATH = "models/best_model.joblib"
if not os.path.exists(MODEL_PATH):
    pytest.skip("Model not trained — run src/train.py first", allow_module_level=True)

from app.main import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

def test_health_returns_ok():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


# ---------------------------------------------------------------------------
# Predict endpoint — structure
# ---------------------------------------------------------------------------

PHISHING_EMAIL = (
    "URGENT: Your account has been suspended. "
    "Click here to verify immediately: http://paypa1-secure.net/login"
)

SAFE_EMAIL = (
    "Hi team, the sprint planning meeting is scheduled for Monday at 10am. "
    "Please review the backlog before joining."
)

def test_predict_returns_expected_fields():
    r = client.post("/predict", json={
        "email_text": PHISHING_EMAIL,
        "include_explanation": False,
    })
    assert r.status_code == 200
    data = r.json()
    assert "label" in data
    assert "confidence" in data
    assert "is_phishing" in data
    assert "top_indicators" in data
    assert "structural_flags" in data
    assert "model_name" in data


def test_predict_confidence_in_range():
    r = client.post("/predict", json={
        "email_text": PHISHING_EMAIL,
        "include_explanation": False,
    })
    data = r.json()
    assert 0.0 <= data["confidence"] <= 1.0


def test_predict_label_matches_is_phishing():
    for email in [PHISHING_EMAIL, SAFE_EMAIL]:
        r = client.post("/predict", json={"email_text": email, "include_explanation": False})
        data = r.json()
        if data["is_phishing"]:
            assert data["label"] == "Phishing Email"
        else:
            assert data["label"] == "Safe Email"


def test_obvious_phishing_flagged():
    r = client.post("/predict", json={"email_text": PHISHING_EMAIL, "include_explanation": False})
    data = r.json()
    # High-confidence phishing email should be flagged
    if data["confidence"] > 0.7:
        assert data["is_phishing"] is True


def test_safe_email_not_flagged():
    r = client.post("/predict", json={"email_text": SAFE_EMAIL, "include_explanation": False})
    data = r.json()
    if data["confidence"] > 0.7:
        assert data["is_phishing"] is False


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_empty_text_rejected():
    r = client.post("/predict", json={"email_text": "", "include_explanation": False})
    assert r.status_code == 422    # Pydantic min_length validation


def test_short_text_rejected():
    r = client.post("/predict", json={"email_text": "hi", "include_explanation": False})
    assert r.status_code == 422


def test_missing_email_text_rejected():
    r = client.post("/predict", json={"include_explanation": False})
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# Structural flags in response
# ---------------------------------------------------------------------------

def test_structural_flags_present_for_phishing():
    r = client.post("/predict", json={"email_text": PHISHING_EMAIL, "include_explanation": False})
    flags = r.json()["structural_flags"]
    # This email clearly has a URL and urgency
    assert flags.get("url_count", 0) >= 1
    assert flags.get("has_urgency", 0) == 1
