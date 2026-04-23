"""
app/schemas.py
Pydantic models for request validation and response serialisation.
"""

from pydantic import BaseModel, Field
from typing import Optional


class EmailRequest(BaseModel):
    email_text: str = Field(
        ...,
        min_length=10,
        description="Raw email body text to classify",
        examples=["Dear customer, your account will be suspended. Click here to verify immediately."]
    )
    include_explanation: bool = Field(
        default=True,
        description="If True, requests an LLM-generated plain-English explanation (Phase 3)"
    )


class PredictionResponse(BaseModel):
    label: str                          # "Phishing Email" or "Safe Email"
    confidence: float                   # 0.0 – 1.0
    is_phishing: bool
    top_indicators: list[str]           # top TF-IDF terms driving prediction
    structural_flags: dict[str, int]    # urgency, url_count, etc.
    explanation: Optional[str] = None   # LLM explanation (Phase 3)
    model_name: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    version: str = "2.0.0"
