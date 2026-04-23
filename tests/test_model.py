"""
tests/test_model.py
Unit tests for feature extraction and model prediction quality.
Run: pytest tests/ -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import pandas as pd
import joblib
import numpy as np

from src.features import clean_text, extract_structural_features, build_feature_matrix


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

PHISHING_SAMPLES = [
    "URGENT: Your PayPal account has been suspended. Click here to verify immediately: http://paypa1-secure.net/login",
    "Dear customer, your bank account will expire in 24 hours. Confirm your details now to avoid suspension!",
    "Congratulations! You won $1,000,000. Click here to claim your prize. Act now — limited time offer!!!",
    "WARNING: Unusual sign-in activity detected. Verify your identity immediately at http://secure-login.ru",
    "Your Apple ID has been locked. Update your payment info at http://apple-id-verify.xyz to restore access.",
]

SAFE_SAMPLES = [
    "Hi John, please find the meeting agenda attached for tomorrow's 10am sync. Let me know if you have questions.",
    "Your order #12345 has shipped and will arrive by Thursday. Track it at ups.com with your tracking number.",
    "Monthly newsletter: Here are the top engineering blog posts from this week. Unsubscribe at any time.",
    "Reminder: The quarterly review is scheduled for Friday at 3pm. Calendar invite sent separately.",
    "Thanks for attending the conference. The slides have been uploaded to the shared drive.",
]

EDGE_CASES = [
    # Legitimate urgency (not phishing)
    "Urgent: Production server is down. Please join the incident call immediately.",
    # Has a URL but legitimate
    "Here is the link to the documentation: https://docs.python.org/3/",
    # Short safe email
    "Can we reschedule to 2pm?",
]


# ---------------------------------------------------------------------------
# Text cleaning tests
# ---------------------------------------------------------------------------

class TestCleanText:
    def test_lowercases(self):
        assert clean_text("HELLO WORLD") == "hello world"

    def test_removes_punctuation(self):
        result = clean_text("Hello, world!")
        assert "," not in result and "!" not in result

    def test_normalises_url(self):
        result = clean_text("Visit http://evil.com now")
        assert "urltoken" in result
        assert "evil" not in result

    def test_normalises_email(self):
        result = clean_text("Contact user@example.com for help")
        assert "emailtoken" in result

    def test_handles_empty(self):
        assert clean_text("") == ""
        assert clean_text(None) == ""

    def test_collapses_whitespace(self):
        result = clean_text("hello    world")
        assert "  " not in result


# ---------------------------------------------------------------------------
# Structural feature tests
# ---------------------------------------------------------------------------

class TestStructuralFeatures:
    def _make_df(self, text):
        return pd.DataFrame({"Email Text": [text]})

    def test_url_count(self):
        df = self._make_df("Go to http://evil.com and also http://bad.net")
        feats = extract_structural_features(df)
        assert feats["url_count"].iloc[0] == 2

    def test_urgency_detected(self):
        df = self._make_df("You must verify your account immediately!")
        feats = extract_structural_features(df)
        assert feats["has_urgency"].iloc[0] == 1

    def test_no_urgency_in_safe(self):
        df = self._make_df("Please find the attached report for Q3.")
        feats = extract_structural_features(df)
        assert feats["has_urgency"].iloc[0] == 0

    def test_exclamation_count(self):
        df = self._make_df("Act now!!! Limited offer!!!")
        feats = extract_structural_features(df)
        assert feats["exclamation_count"].iloc[0] == 6

    def test_dollar_sign(self):
        df = self._make_df("You won $1,000,000!")
        feats = extract_structural_features(df)
        assert feats["dollar_sign"].iloc[0] == 1

    def test_link_mismatch(self):
        df = self._make_df("Click here to login at http://fake.com")
        feats = extract_structural_features(df)
        assert feats["link_mismatch"].iloc[0] == 1


# ---------------------------------------------------------------------------
# Model inference tests (require trained model)
# ---------------------------------------------------------------------------

MODEL_PATH = "models/best_model.joblib"
VEC_PATH   = "models/vectorizer.joblib"

@pytest.fixture(scope="module")
def loaded_model():
    if not os.path.exists(MODEL_PATH):
        pytest.skip("Trained model not found — run src/train.py first")
    model = joblib.load(MODEL_PATH)
    vec   = joblib.load(VEC_PATH)
    return model, vec


def predict_single(text, model, vec):
    df = pd.DataFrame({"Email Text": [text]})
    X, _ = build_feature_matrix(df, vectorizer=vec, fit=False)
    return int(model.predict(X)[0])


class TestModelPredictions:
    def test_obvious_phishing_detected(self, loaded_model):
        model, vec = loaded_model
        results = [predict_single(t, model, vec) for t in PHISHING_SAMPLES]
        phishing_rate = sum(results) / len(results)
        assert phishing_rate >= 0.8, f"Only {phishing_rate:.0%} of phishing emails detected"

    def test_safe_emails_not_flagged(self, loaded_model):
        model, vec = loaded_model
        results = [predict_single(t, model, vec) for t in SAFE_SAMPLES]
        safe_rate = 1 - sum(results) / len(results)
        assert safe_rate >= 0.6, f"Only {safe_rate:.0%} of safe emails correctly classified"

    def test_output_is_binary(self, loaded_model):
        model, vec = loaded_model
        result = predict_single(PHISHING_SAMPLES[0], model, vec)
        assert result in (0, 1)

    def test_confidence_in_range(self, loaded_model):
        model, vec = loaded_model
        if not hasattr(model, "predict_proba"):
            pytest.skip("Model doesn't support predict_proba")
        df = pd.DataFrame({"Email Text": [PHISHING_SAMPLES[0]]})
        X, _ = build_feature_matrix(df, vectorizer=vec, fit=False)
        proba = model.predict_proba(X)[0]
        assert 0.0 <= proba[0] <= 1.0
        assert 0.0 <= proba[1] <= 1.0
        assert abs(proba.sum() - 1.0) < 1e-5
