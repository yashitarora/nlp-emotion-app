"""
Text preprocessing pipeline for emotion classification.

Mirrors the exact preprocessing used in NLPproject.ipynb:
  lower → strip punctuation → strip digits → strip non-ASCII (emojis)
  → NLTK stopword removal (whitespace tokenization, no NLTK punkt).
"""
from __future__ import annotations

import re
import string
from pathlib import Path
from typing import Iterable

import nltk
import pandas as pd
from nltk.corpus import stopwords


# ---------------------------------------------------------------------------
# NLTK bootstrap (idempotent — safe to call from anywhere)
# ---------------------------------------------------------------------------
def ensure_nltk() -> None:
    for pkg in ("stopwords",):
        try:
            stopwords.words("english")
        except LookupError:
            nltk.download(pkg, quiet=True)


# ---------------------------------------------------------------------------
# Cleaning primitives (kept identical to the notebook behaviour)
# ---------------------------------------------------------------------------
def to_lower(text: str) -> str:
    return text.lower()


def remove_punc(text: str) -> str:
    """Drop every character in `string.punctuation`."""
    return text.translate(str.maketrans("", "", string.punctuation))


def remove_numbers(text: str) -> str:
    """Concatenate only non-digit characters (preserves original ordering)."""
    return "".join(ch for ch in text if not ch.isdigit())


def remove_emojis(text: str) -> str:
    """Keep only ASCII characters → strips emojis and most symbols."""
    return "".join(ch for ch in text if ch.isascii())


def remove_stopwords(text: str, stop_words: Iterable[str]) -> str:
    """Whitespace split + stopword filter (same as the notebook)."""
    stop_set = set(stop_words)
    return " ".join(w for w in text.split() if w not in stop_set)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load the Emotion dataset (text;emotion)."""
    df = pd.read_csv(path, sep=";", header=None, names=["text", "emotion"])
    df = df.dropna(subset=["text", "emotion"]).reset_index(drop=True)
    return df


def clean_texts(
    texts: Iterable[str], stop_words: Iterable[str] | None = None
) -> list[str]:
    """Apply the full notebook cleaning pipeline to an iterable of strings."""
    ensure_nltk()
    sw = stop_words if stop_words is not None else set(stopwords.words("english"))
    cleaned: list[str] = []
    for t in texts:
        if not isinstance(t, str):
            t = "" if t is None else str(t)
        t = to_lower(t)
        t = remove_punc(t)
        t = remove_numbers(t)
        t = remove_emojis(t)
        t = remove_stopwords(t, sw)
        # collapse extra whitespace left by all the stripping
        t = re.sub(r"\s+", " ", t).strip()
        cleaned.append(t)
    return cleaned


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with cleaned `text` and an integer `label` column."""
    ensure_nltk()
    out = df.copy()
    out["text"] = clean_texts(out["text"].tolist())
    out = out[out["text"].astype(bool)]  # drop rows that became empty
    out = out.reset_index(drop=True)

    unique = sorted(out["emotion"].unique().tolist())
    mapping = {name: idx for idx, name in enumerate(unique)}
    out["label"] = out["emotion"].map(mapping)
    return out, mapping


if __name__ == "__main__":
    # quick smoke test
    here = Path(__file__).resolve().parent.parent
    df = load_dataset(here / "data" / "train.txt")
    cleaned, label_map = clean_dataframe(df)
    print(f"Loaded {len(df):,} rows → cleaned {len(cleaned):,}")
    print("Label map:", label_map)
    print(cleaned.head())
