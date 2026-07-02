"""
EmotionSense — Professional Emotion Classification App
=====================================================

A multi-page Streamlit application that demonstrates an end-to-end NLP
pipeline for classifying text into 6 emotions: anger, fear, joy, love,
sadness, surprise.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Paths & config
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
DATA_PATH = APP_DIR / "data" / "train.txt"


EMOTION_META = {
    "anger":    {"emoji": "😠", "color": "#E74C3C", "blurb": "Hostility, frustration, irritation."},
    "fear":     {"emoji": "😨", "color": "#8E44AD", "blurb": "Anxiety, dread, apprehension."},
    "joy":      {"emoji": "😄", "color": "#F1C40F", "blurb": "Happiness, delight, elation."},
    "love":     {"emoji": "❤️", "color": "#E91E63", "blurb": "Affection, warmth, attachment."},
    "sadness":  {"emoji": "😢", "color": "#3498DB", "blurb": "Sorrow, grief, disappointment."},
    "surprise": {"emoji": "😲", "color": "#1ABC9C", "blurb": "Astonishment, wonder, shock."},
}


# ---------------------------------------------------------------------------
# Page config (must be first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EmotionSense · NLP Emotion Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "EmotionSense — a 6-class emotion classifier built with scikit-learn + Streamlit.",
        "Get Help": "https://github.com/yashitarora/nlp-emotion-app",
    },
)


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model…")
def load_pipeline():
    return joblib.load(MODEL_DIR / "best_model.joblib")


@st.cache_data(show_spinner="Loading metrics…")
def load_metrics():
    return json.loads((MODEL_DIR / "metrics.json").read_text())


@st.cache_data(show_spinner="Loading dataset…")
def load_dataset():
    df = pd.read_csv(DATA_PATH, sep=";", header=None, names=["text", "emotion"])
    df["len_chars"] = df["text"].str.len()
    df["len_words"] = df["text"].str.split().str.len()
    return df


def inject_css() -> None:
    """Inject a small custom stylesheet for a polished look."""
    st.markdown(
        """
        <style>
        /* Brand font */
        html, body, [class*="css"]  { font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }
        .stApp header { background: rgba(0,0,0,0); }

        /* Hero */
        .hero {
            padding: 2.2rem 2.4rem;
            border-radius: 18px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
            color: white;
            box-shadow: 0 12px 32px rgba(102,126,234,0.25);
            margin-bottom: 1.5rem;
        }
        .hero h1 { font-size: 2.6rem; margin: 0 0 0.4rem 0; font-weight: 800; letter-spacing: -0.02em; }
        .hero p  { font-size: 1.05rem; opacity: 0.92; margin: 0; }

        /* Emotion card */
        .emo-card {
            border-radius: 14px;
            padding: 1.4rem 1.4rem 1.2rem 1.4rem;
            color: white;
            box-shadow: 0 6px 20px rgba(0,0,0,0.08);
        }
        .emo-card .emoji { font-size: 2.6rem; }
        .emo-card .name  { font-size: 1.5rem; font-weight: 700; margin-top: 0.2rem; }
        .emo-card .conf  { font-size: 1.05rem; opacity: 0.95; margin-top: 0.3rem; }

        /* Soft footer */
        .footer { color: #777; font-size: 0.85rem; text-align: center; padding: 1.5rem 0 0.5rem 0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_home() -> None:
    hero(
        "🧠 EmotionSense",
        "Classify text into 6 emotions using TF-IDF + Logistic Regression — "
        "an end-to-end NLP pipeline with a polished UI.",
    )

    metrics = load_metrics()
    best = metrics["best_model"]
    acc = metrics["best_accuracy"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best model", best)
    c2.metric("Accuracy", f"{acc*100:.2f}%")
    c3.metric("Classes", 6)
    c4.metric("Training rows", f"{metrics['rows_used']:,}")

    st.markdown("### ✨ What you can do")
    cols = st.columns(3)
    cards = [
        ("🔍", "Explore data", "Browse the 16,000-row Emotion dataset, with distribution & length stats."),
        ("📊", "Compare models", "See how MultinomialNB and Logistic Regression stack up on BoW vs TF-IDF."),
        ("💬", "Live predictor", "Type any sentence and get the predicted emotion with confidence scores."),
    ]
    for col, (icon, title, desc) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div style="border:1px solid #eee; border-radius:14px; padding:1.2rem;
                            background:#fff; height: 100%; box-shadow:0 4px 14px rgba(0,0,0,0.04);">
                  <div style="font-size:1.8rem;">{icon}</div>
                  <div style="font-weight:700; font-size:1.1rem; margin:0.3rem 0;">{title}</div>
                  <div style="color:#555; font-size:0.95rem;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### 🎭 Emotions detected")
    grid = st.columns(3)
    for (name, meta), col in zip(EMOTION_META.items(), grid * 2):
        with col:
            st.markdown(
                f"""
                <div class="emo-card" style="background:{meta['color']};">
                  <div class="emoji">{meta['emoji']}</div>
                  <div class="name">{name.capitalize()}</div>
                  <div style="opacity:0.95; font-size:0.95rem;">{meta['blurb']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        "<div class='footer'>Built with ❤ using scikit-learn & Streamlit · "
        f"Last updated {datetime.now().strftime('%b %Y')}</div>",
        unsafe_allow_html=True,
    )


def page_data() -> None:
    hero("📦 Data Explorer", "Inspect the Emotion dataset before modeling.")
    df = load_dataset()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total rows", f"{len(df):,}")
    c2.metric("Unique emotions", df["emotion"].nunique())
    c3.metric("Avg chars / text", f"{df['len_chars'].mean():.1f}")
    c4.metric("Avg words / text", f"{df['len_words'].mean():.1f}")

    st.markdown("#### Class distribution")
    counts = df["emotion"].value_counts().reindex(EMOTION_META.keys()).fillna(0).astype(int)
    st.bar_chart(counts, height=320)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Text length (characters)")
        st.bar_chart(df["len_chars"].describe().drop("count").round(1), height=240)
    with c2:
        st.markdown("#### Sample rows")
        st.dataframe(df.sample(10, random_state=1)[["text", "emotion"]], use_container_width=True, height=240)

    st.markdown("#### 🔎 Search the dataset")
    query = st.text_input("Filter by keyword (case-insensitive)")
    if query:
        mask = df["text"].str.contains(query, case=False, na=False)
        st.write(f"**{mask.sum():,} matches**")
        st.dataframe(df[mask].head(200), use_container_width=True, height=320)


def page_models() -> None:
    hero("📊 Model Performance", "Side-by-side comparison of the three trained models.")
    metrics = load_metrics()

    # Headline table
    rows = [
        {
            "Model": m["model"],
            "Accuracy": m["accuracy"],
            "Precision (macro)": m["precision_macro"],
            "Recall (macro)": m["recall_macro"],
            "F1 (macro)": m["f1_macro"],
        }
        for m in metrics["models"]
    ]
    df = pd.DataFrame(rows).set_index("Model")
    st.dataframe(
        df.style.format("{:.4f}").background_gradient(cmap="YlGnBu", axis=None),
        use_container_width=True,
    )

    # Side-by-side accuracy bar
    st.markdown("#### Accuracy comparison")
    st.bar_chart(df["Accuracy"], height=280)

    # Best model detail
    best_name = metrics["best_model"]
    best = next(m for m in metrics["models"] if m["model"] == best_name)
    st.markdown(f"#### 🏆 Best model: **{best_name}**")
    rep_df = (
        pd.DataFrame(best["report"]).transpose().round(3).drop(["accuracy"], errors="ignore")
    )
    st.dataframe(rep_df, use_container_width=True)

    # Confusion matrix image
    cm_path = MODEL_DIR / "confusion_matrix.png"
    if cm_path.exists():
        st.markdown("#### Confusion matrix")
        st.image(str(cm_path), use_container_width=True)


def page_predict() -> None:
    hero("💬 Live Predictor", "Type any sentence — the model returns an emotion with confidence.")
    pipe = load_pipeline()
    label_map_rev = json.loads((MODEL_DIR / "label_map_reverse.json").read_text())
    # label_map_reverse maps "0" → "anger"; invert to "anger" → 0 for the UI
    name_to_id = {v: int(k) for k, v in label_map_rev.items()}

    examples = [
        "I just got promoted — I'm over the moon!",
        "Why would you say that to me? I'm furious.",
        "She looked at me with such tenderness in her eyes.",
        "I'm terrified of what might happen tomorrow.",
        "I can't believe he actually remembered my birthday.",
        "The news hit me hard and I just started crying.",
    ]
    ex_col, _ = st.columns([1, 2])
    with ex_col:
        choice = st.selectbox("Or pick an example", ["—"] + examples)
    text = st.text_area(
        "Your text",
        value="" if choice == "—" else choice,
        height=140,
        placeholder="e.g. I'm so excited for the weekend!",
    )

    if st.button("🔮 Predict emotion", type="primary", use_container_width=False):
        if not text.strip():
            st.warning("Please enter some text first.")
            return

        proba = pipe.predict_proba([text])[0]
        classes = pipe.classes_
        top_idx = int(proba.argmax())
        top_label = label_map_rev[str(int(classes[top_idx]))]
        top_prob = float(proba[top_idx])

        meta = EMOTION_META[top_label]
        st.markdown(
            f"""
            <div class="emo-card" style="background:{meta['color']};">
              <div class="emoji">{meta['emoji']}</div>
              <div class="name">{top_label.capitalize()}</div>
              <div class="conf">Confidence: {top_prob*100:.1f}%</div>
            </div>
            <br/>
            """,
            unsafe_allow_html=True,
        )

        # Probability table + chart
        df = pd.DataFrame(
            {
                "emotion": [label_map_rev[str(int(c))] for c in classes],
                "probability": proba,
            }
        ).sort_values("probability", ascending=False).reset_index(drop=True)
        df["probability"] = (df["probability"] * 100).round(2)

        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("#### Confidence across all classes")
            st.bar_chart(
                df.set_index("emotion")["probability"],
                height=320,
                color=meta["color"],
            )
        with c2:
            st.markdown("#### Numeric breakdown")
            st.dataframe(df, use_container_width=True, height=320)


def page_about() -> None:
    hero("ℹ️ About", "How the pipeline was built, and how to run it locally.")
    st.markdown(
        """
        **EmotionSense** is an end-to-end NLP project that classifies short
        sentences into 6 emotions using classical machine learning.

        #### Pipeline
        1. **Load** the 16,000-row `train.txt` (text;emotion).
        2. **Clean** → lowercase, strip punctuation / digits / non-ASCII.
        3. **Stopword removal** with NLTK (English).
        4. **Vectorize** with BoW (Count) and TF-IDF.
        5. **Train** Multinomial Naive Bayes and Logistic Regression.
        6. **Pick the best** by accuracy on a held-out 20% test split.

        #### Results
        | Model | Accuracy | F1 (macro) |
        |---|---|---|
        | MultinomialNB + BoW | ~78% | 0.63 |
        | MultinomialNB + TF-IDF | ~67% | 0.42 |
        | **LogisticRegression + TF-IDF** | **~86%** | **0.81** |

        #### Run it locally
        ```bash
        git clone https://github.com/yashitarora/nlp-emotion-app
        cd nlp-emotion-app
        python -m venv .venv && source .venv/bin/activate
        pip install -r requirements.txt
        python src/train.py          # retrain & save artifacts
        streamlit run app.py
        ```
        """
    )


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
PAGES = {
    "🏠 Home": page_home,
    "📦 Data Explorer": page_data,
    "📊 Model Performance": page_models,
    "💬 Live Predictor": page_predict,
    "ℹ️ About": page_about,
}


def main() -> None:
    inject_css()
    with st.sidebar:
        st.markdown("## 🧠 EmotionSense")
        st.caption("NLP · 6-class emotion classification")
        st.markdown("---")
        choice = st.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")
        st.markdown("---")
        st.caption("© " + str(datetime.now().year) + " Yashit Arora")
    PAGES[choice]()


if __name__ == "__main__":
    main()
