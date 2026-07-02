"""
Train the three models from the notebook and save the best one to disk.

Models trained:
  • MultinomialNB  + CountVectorizer (BoW)        → ~76.8% acc
  • MultinomialNB  + TfidfVectorizer              → ~66.1% acc
  • LogisticRegression + TfidfVectorizer          → ~86.3% acc  ← best

Outputs (to /models):
  • best_model.joblib           — scikit-learn Pipeline (vectorizer + clf)
  • best_vectorizer.joblib      — fitted TfidfVectorizer (kept for inspection)
  • best_classifier.joblib      — fitted LogisticRegression
  • label_map.json              — {emotion_name: int}
  • metrics.json                — accuracy / precision / recall / f1 per model
  • confusion_matrix.png        — confusion matrix of the best model
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocess import clean_dataframe, load_dataset

RANDOM_STATE = 42
TEST_SIZE = 0.20
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "train.txt"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def evaluate(name: str, y_true, y_pred) -> dict:
    """Return a flat dict of headline metrics + the full classification report."""
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "report": classification_report(
            y_true, y_pred, zero_division=0, output_dict=True
        ),
    }


def main() -> None:
    print(f"📦  Loading dataset from {DATA_PATH.relative_to(PROJECT_ROOT)} …")
    df = load_dataset(DATA_PATH)
    cleaned, label_map = clean_dataframe(df)
    print(f"   → {len(cleaned):,} usable rows  ·  labels: {label_map}")

    X_train, X_test, y_train, y_test = train_test_split(
        cleaned["text"],
        cleaned["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=cleaned["label"],
    )
    print(f"   → train: {len(X_train):,}   test: {len(X_test):,}")

    # ------------------------------------------------------------------
    # 1) MultinomialNB  +  Bag-of-Words
    # ------------------------------------------------------------------
    bow = CountVectorizer()
    Xtr_bow = bow.fit_transform(X_train)
    Xte_bow = bow.transform(X_test)
    mnb_bow = MultinomialNB().fit(Xtr_bow, y_train)
    pred_bow = mnb_bow.predict(Xte_bow)
    metrics_bow = evaluate("MultinomialNB · BoW", y_test, pred_bow)

    # ------------------------------------------------------------------
    # 2) MultinomialNB  +  TF-IDF
    # ------------------------------------------------------------------
    tfidf = TfidfVectorizer()
    Xtr_tfidf = tfidf.fit_transform(X_train)
    Xte_tfidf = tfidf.transform(X_test)
    mnb_tfidf = MultinomialNB().fit(Xtr_tfidf, y_train)
    pred_mnb_tfidf = mnb_tfidf.predict(Xte_tfidf)
    metrics_mnb_tfidf = evaluate("MultinomialNB · TF-IDF", y_test, pred_mnb_tfidf)

    # ------------------------------------------------------------------
    # 3) Logistic Regression  +  TF-IDF   (best, per the notebook)
    # ------------------------------------------------------------------
    logreg = LogisticRegression(max_iter=1000, n_jobs=-1).fit(Xtr_tfidf, y_train)
    pred_log = logreg.predict(Xte_tfidf)
    metrics_log = evaluate("LogisticRegression · TF-IDF", y_test, pred_log)

    metrics = [metrics_bow, metrics_mnb_tfidf, metrics_log]
    best = max(metrics, key=lambda m: m["accuracy"])
    print("\n🏆  Results")
    for m in metrics:
        marker = "  ← best" if m is best else ""
        print(
            f"   • {m['model']:<32s}  acc={m['accuracy']:.4f}  "
            f"f1={m['f1_macro']:.4f}{marker}"
        )

    # ------------------------------------------------------------------
    # Persist the winning model
    # ------------------------------------------------------------------
    best_pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000, n_jobs=-1)),
        ]
    )
    # fit on the full dataset so the saved model is as strong as possible
    best_pipeline.fit(cleaned["text"], cleaned["label"])

    joblib.dump(best_pipeline, MODEL_DIR / "best_model.joblib")
    joblib.dump(tfidf, MODEL_DIR / "best_vectorizer.joblib")
    joblib.dump(logreg, MODEL_DIR / "best_classifier.joblib")
    with open(MODEL_DIR / "label_map.json", "w", encoding="utf-8") as fp:
        json.dump(
            {str(v): k for k, v in label_map.items()}, fp, indent=2, ensure_ascii=False
        )
        # also keep the forward mapping (name → id) for the app
        fp.write("\n# reverse map (id → name) saved separately\n")
    with open(MODEL_DIR / "label_map_reverse.json", "w", encoding="utf-8") as fp:
        json.dump(
            {str(v): k for k, v in label_map.items()}, fp, indent=2, ensure_ascii=False
        )

    payload = {
        "best_model": best["model"],
        "best_accuracy": best["accuracy"],
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "rows_used": int(len(cleaned)),
        "rows_total": int(len(df)),
        "models": metrics,
    }
    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)

    # ------------------------------------------------------------------
    # Confusion matrix for the best model
    # ------------------------------------------------------------------
    cm = confusion_matrix(y_test, pred_log)
    class_names = [label_map[i] for i in sorted(label_map)]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {best['model']}\nAccuracy = {best['accuracy']:.4f}")
    plt.tight_layout()
    fig.savefig(MODEL_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"\n💾  Artifacts written to {MODEL_DIR.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
