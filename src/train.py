"""
src/train.py
Train and benchmark multiple classifiers.
Saves the best model + vectorizer to models/.
"""

import os
import time
import warnings
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb

from features import build_feature_matrix, save_vectorizer

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_PATH   = "data/Phishing_Email.csv"
MODELS_DIR  = "models"
RANDOM_SEED = 42
TEST_SIZE   = 0.2

os.makedirs(MODELS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load_data(path: str = DATA_PATH):
    df = pd.read_csv(path)
    print(f"Dataset loaded: {len(df):,} rows")
    print(f"Columns: {list(df.columns)}")

    # Normalise column names (the Kaggle dataset uses 'Email Text' and 'Email Type')
    df.columns = [c.strip() for c in df.columns]
    if "Email Type" not in df.columns:
        raise ValueError("Expected column 'Email Type' not found. Check CSV column names.")

    df["label"] = (df["Email Type"].str.strip() == "Phishing Email").astype(int)
    df = df.dropna(subset=["Email Text"])

    print(f"\nClass distribution:")
    print(df["label"].value_counts().rename({0: "Safe Email", 1: "Phishing Email"}))
    return df


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

def get_models():
    """Return dict of model_name → estimator."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "Complement Naive Bayes": ComplementNB(alpha=0.1),
        "Linear SVM": LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=1,      # adjust if imbalanced
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            n_jobs=-1,
            tree_method="hist",      # M1-compatible (no CUDA)
        ),
    }


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------

def evaluate_model(model, X_test, y_test, name: str) -> dict:
    """Return a metrics dict for a fitted model."""
    y_pred = model.predict(X_test)
    return {
        "Model": name,
        "Accuracy":  round(accuracy_score(y_test, y_pred) * 100, 2),
        "Precision": round(precision_score(y_test, y_pred, pos_label=1) * 100, 2),
        "Recall":    round(recall_score(y_test, y_pred, pos_label=1) * 100, 2),
        "F1":        round(f1_score(y_test, y_pred, pos_label=1) * 100, 2),
    }


def train_all(df: pd.DataFrame):
    print("\n" + "="*60)
    print("Building feature matrix …")
    t0 = time.time()

    X, vectorizer = build_feature_matrix(df, fit=True)
    y = df["label"].values

    # Train / test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"Feature matrix: {X.shape}  ({time.time()-t0:.1f}s)")

    # Apply SMOTE to training set only
    print("\nApplying SMOTE to training set …")
    smote = SMOTE(random_state=RANDOM_SEED)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE — train size: {X_train_res.shape[0]:,}")

    models   = get_models()
    results  = []
    fitted   = {}

    print("\n" + "="*60)
    print(f"{'Model':<28} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7}  {'Time':>6}")
    print("-"*60)

    for name, model in models.items():
        t1 = time.time()
        model.fit(X_train_res, y_train_res)
        elapsed = time.time() - t1
        metrics = evaluate_model(model, X_test, y_test, name)
        metrics["Train_time_s"] = round(elapsed, 1)
        results.append(metrics)
        fitted[name] = model
        print(
            f"{name:<28} {metrics['Accuracy']:>6}% {metrics['Precision']:>6}% "
            f"{metrics['Recall']:>6}% {metrics['F1']:>6}%  {elapsed:>5.1f}s"
        )

    # Best model by F1
    results_df = pd.DataFrame(results)
    best_row   = results_df.loc[results_df["F1"].idxmax()]
    best_name  = best_row["Model"]
    best_model = fitted[best_name]

    print("\n" + "="*60)
    print(f"Best model: {best_name}  (F1 = {best_row['F1']}%)")

    # Full classification report for best model
    y_pred_best = best_model.predict(X_test)
    print("\nDetailed classification report:")
    print(classification_report(y_test, y_pred_best,
                                 target_names=["Safe Email", "Phishing Email"]))

    # Save artefacts
    save_vectorizer(vectorizer, f"{MODELS_DIR}/vectorizer.joblib")
    joblib.dump(best_model, f"{MODELS_DIR}/best_model.joblib")
    joblib.dump({"name": best_name}, f"{MODELS_DIR}/model_meta.joblib")
    print(f"\nSaved → {MODELS_DIR}/best_model.joblib")
    print(f"Saved → {MODELS_DIR}/vectorizer.joblib")

    # Save benchmark results as CSV for README
    results_df.to_csv(f"{MODELS_DIR}/benchmark_results.csv", index=False)

    # Plots
    _plot_benchmark(results_df)
    _plot_confusion(y_test, y_pred_best, best_name)

    return best_model, vectorizer, results_df


def _plot_benchmark(results_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(results_df))
    width = 0.2
    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    colors  = ["#1D9E75", "#7F77DD", "#BA7517", "#D85A30"]

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        ax.bar(x + i * width, results_df[metric], width, label=metric, color=color, alpha=0.85)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(results_df["Model"], rotation=20, ha="right", fontsize=9)
    ax.set_ylim(85, 100)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model benchmark — phishing email detection")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{MODELS_DIR}/benchmark.png", dpi=150)
    plt.close()
    print(f"Plot saved → {MODELS_DIR}/benchmark.png")


def _plot_confusion(y_test, y_pred, model_name: str):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Safe", "Phishing"],
                yticklabels=["Safe", "Phishing"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix — {model_name}")
    plt.tight_layout()
    plt.savefig(f"{MODELS_DIR}/confusion_matrix.png", dpi=150)
    plt.close()
    print(f"Plot saved → {MODELS_DIR}/confusion_matrix.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    df = load_data()
    best_model, vectorizer, results = train_all(df)
    print("\nTraining complete. Run the API with:")
    print("  uvicorn app.main:app --reload")
