"""
src/features.py
Feature extraction for phishing email detection.
Handles both text-based and header-based features.
"""

import re
import string
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
import joblib


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Lowercase, remove punctuation, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " urltoken ", text)   # normalise URLs
    text = re.sub(r"\S+@\S+", " emailtoken ", text)         # normalise emails
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def batch_clean(texts):
    """Apply clean_text to a pandas Series or list."""
    if isinstance(texts, pd.Series):
        return texts.apply(clean_text)
    return [clean_text(t) for t in texts]


# ---------------------------------------------------------------------------
# Header / structural features  (extracted from raw email text heuristics)
# ---------------------------------------------------------------------------

def extract_structural_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a numeric feature matrix from email text heuristics.
    Works even without parsed headers — uses regex on raw text.

    Features:
        url_count          — number of URLs found
        has_urgency        — urgency words present
        has_action_words   — click/verify/confirm etc.
        exclamation_count  — number of '!'
        caps_ratio         — fraction of uppercase characters
        link_mismatch      — 'click here' / 'login' with a URL present
        reply_to_mismatch  — Reply-To differs from From (heuristic)
        dollar_sign        — $ present
        has_attachment_ref — 'attachment' / 'attached' mentioned
    """
    texts = df["Email Text"].fillna("").astype(str)

    urgency_words = r"(urgent|immediately|verify|suspend|expire|confirm|limited|action required)"
    action_words  = r"(click here|log in|login|verify|update|confirm|validate)"

    features = pd.DataFrame()
    features["url_count"]          = texts.apply(lambda t: len(re.findall(r"http\S+|www\S+", t)))
    features["has_urgency"]        = texts.str.contains(urgency_words, case=False, regex=True).astype(int)
    features["has_action_words"]   = texts.str.contains(action_words, case=False, regex=True).astype(int)
    features["exclamation_count"]  = texts.apply(lambda t: t.count("!"))
    features["caps_ratio"]         = texts.apply(lambda t: sum(1 for c in t if c.isupper()) / max(len(t), 1))
    features["link_mismatch"]      = (features["url_count"] > 0) & features["has_action_words"].astype(bool)
    features["link_mismatch"]      = features["link_mismatch"].astype(int)
    features["dollar_sign"]        = texts.str.contains(r"\$", regex=True).astype(int)
    features["has_attachment_ref"] = texts.str.contains(r"attach", case=False).astype(int)
    features["reply_to_mismatch"]  = texts.str.contains(r"reply-to", case=False).astype(int)

    return features.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Combined feature builder (TF-IDF + structural)
# ---------------------------------------------------------------------------

def build_feature_matrix(df: pd.DataFrame, vectorizer: TfidfVectorizer = None, fit: bool = True):
    """
    Returns (X, vectorizer) where X is a scipy sparse matrix or numpy array
    combining TF-IDF and structural features.

    Args:
        df:          DataFrame with 'Email Text' column
        vectorizer:  pass an existing vectorizer when fit=False (inference)
        fit:         True during training, False during inference

    Returns:
        X            combined feature matrix (numpy dense)
        vectorizer   fitted TfidfVectorizer
    """
    from scipy.sparse import hstack, csr_matrix

    cleaned = batch_clean(df["Email Text"])

    if fit:
        vectorizer = TfidfVectorizer(
            max_features=15_000,
            ngram_range=(1, 2),       # unigrams + bigrams
            sublinear_tf=True,        # log(1+tf) — better for sparse text
            min_df=2,
            strip_accents="unicode",
        )
        tfidf_matrix = vectorizer.fit_transform(cleaned)
    else:
        tfidf_matrix = vectorizer.transform(cleaned)

    structural = extract_structural_features(df)
    structural_sparse = csr_matrix(structural.values.astype(np.float32))

    X = hstack([tfidf_matrix, structural_sparse])
    return X, vectorizer


def save_vectorizer(vectorizer: TfidfVectorizer, path: str = "models/vectorizer.joblib"):
    """Persist vectorizer to disk."""
    joblib.dump(vectorizer, path)
    print(f"Vectorizer saved → {path}")


def load_vectorizer(path: str = "models/vectorizer.joblib") -> TfidfVectorizer:
    return joblib.load(path)
