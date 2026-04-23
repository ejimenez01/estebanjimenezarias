"""
gradio_app.py
Public-facing Gradio interface for Hugging Face Spaces.
Deploy by pushing this file + models/ + src/ to a HF Space repo.

Run locally: python gradio_app.py
"""

import os
import sys
import pandas as pd
import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from src.features import build_feature_matrix, extract_structural_features, clean_text

import gradio as gr

# ---------------------------------------------------------------------------
# Load model once
# ---------------------------------------------------------------------------

MODEL_PATH = "models/best_model.joblib"
VEC_PATH   = "models/vectorizer.joblib"
META_PATH  = "models/model_meta.joblib"

model      = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VEC_PATH)
meta       = joblib.load(META_PATH) if os.path.exists(META_PATH) else {}
model_name = meta.get("name", "ML Model")


# ---------------------------------------------------------------------------
# LLM explanation
# ---------------------------------------------------------------------------

def get_explanation(email_text, label, confidence, indicators, structural):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return "_Set ANTHROPIC_API_KEY in Space secrets to enable AI explanations._"
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        prompt = f"""You are a cybersecurity analyst explaining a phishing detection result.

Result: {label} ({confidence:.0%} confidence)
Top signals: {', '.join(indicators) if indicators else 'none found'}
Structural flags: {structural}
Email (first 600 chars): {email_text[:600]}

Write 2-3 sentences explaining the key red flags (or why it looks safe) in plain English for a non-technical user."""

        msg = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=250,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text.strip()
    except Exception as e:
        return f"Explanation unavailable: {e}"


# ---------------------------------------------------------------------------
# Prediction function
# ---------------------------------------------------------------------------

def predict(email_text: str, explain: bool):
    if not email_text or len(email_text.strip()) < 10:
        return "⚠️ Please enter a longer email text.", "", "", ""

    df = pd.DataFrame({"Email Text": [email_text]})
    X, _ = build_feature_matrix(df, vectorizer=vectorizer, fit=False)

    raw_pred = model.predict(X)[0]
    is_phish = bool(raw_pred == 1)
    label    = "🚨 Phishing Email" if is_phish else "✅ Safe Email"

    # Confidence
    if hasattr(model, "predict_proba"):
        proba      = model.predict_proba(X)[0]
        confidence = float(proba[1] if is_phish else proba[0])
    elif hasattr(model, "decision_function"):
        score      = float(model.decision_function(X)[0])
        confidence = 1 / (1 + np.exp(-score))
        if not is_phish:
            confidence = 1 - confidence
    else:
        confidence = 0.5

    # Structural flags
    structural_df  = extract_structural_features(df)
    structural     = structural_df.iloc[0].astype(int).to_dict()
    flags_text     = "\n".join(
        f"• {k.replace('_', ' ').title()}: {'Yes' if v else 'No'}"
        for k, v in structural.items()
    )

    # Top indicators
    indicators = []
    if hasattr(model, "coef_"):
        feature_names = list(vectorizer.get_feature_names_out())
        coef          = model.coef_[0] if model.coef_.ndim > 1 else model.coef_
        cleaned_words = set(clean_text(email_text).split())
        phishing_coef = {
            n: c for n, c in zip(feature_names, coef[:len(feature_names)])
            if n in cleaned_words and c > 0
        }
        indicators = sorted(phishing_coef, key=phishing_coef.get, reverse=True)[:6]

    indicators_text = ", ".join(indicators) if indicators else "N/A"
    confidence_text = f"{confidence:.1%}"

    # LLM explanation
    explanation = ""
    if explain:
        explanation = get_explanation(email_text, label, confidence, indicators, structural)

    summary = f"{label}\nConfidence: {confidence_text}\nModel: {model_name}"
    return summary, flags_text, indicators_text, explanation


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

EXAMPLE_PHISHING = (
    "URGENT: Your PayPal account has been suspended due to unusual activity. "
    "Please click here immediately to verify your identity and restore access: "
    "http://paypa1-secure-login.net/verify?id=123456. "
    "Failure to act within 24 hours will result in permanent account closure!!!"
)

EXAMPLE_SAFE = (
    "Hi Sarah, just a reminder that our team retrospective is scheduled for "
    "Thursday at 3pm. I've attached the agenda for your review. "
    "Please let me know if you'd like to add any topics. Thanks, Mike."
)

with gr.Blocks(title="Phishing Email Detector", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
# 🛡️ Phishing Email Detector
**AI-powered email classification** combining classical ML with LLM-generated explanations.

Paste an email body below to check if it's a phishing attempt.
"""
    )

    with gr.Row():
        with gr.Column(scale=2):
            email_input = gr.Textbox(
                label="Email text",
                placeholder="Paste the email body here…",
                lines=8,
                max_lines=20,
            )
            explain_toggle = gr.Checkbox(
                label="Generate AI explanation (requires ANTHROPIC_API_KEY)",
                value=True,
            )
            submit_btn = gr.Button("Analyze email", variant="primary")

        with gr.Column(scale=1):
            result_output     = gr.Textbox(label="Result", lines=4, interactive=False)
            flags_output      = gr.Textbox(label="Structural flags", lines=8, interactive=False)
            indicators_output = gr.Textbox(label="Top phishing signals", lines=2, interactive=False)
            explanation_out   = gr.Textbox(label="AI explanation", lines=5, interactive=False)

    gr.Examples(
        examples=[[EXAMPLE_PHISHING, True], [EXAMPLE_SAFE, False]],
        inputs=[email_input, explain_toggle],
        label="Try these examples",
    )

    submit_btn.click(
        fn=predict,
        inputs=[email_input, explain_toggle],
        outputs=[result_output, flags_output, indicators_output, explanation_out],
    )

    gr.Markdown(
        f"""
---
**Model:** {model_name} | **Built by:** Esteban Jimenez Arias
[GitHub](https://github.com/ejimenez01/phishing-email-detector)
"""
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
