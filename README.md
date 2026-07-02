# 🧠 EmotionSense — NLP Emotion Classifier

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Made with ❤](https://img.shields.io/badge/Made%20with-❤-ff69b4)](#)

A polished, end-to-end **NLP application** that classifies short text into
**6 emotions** (anger, fear, joy, love, sadness, surprise) using classical
machine learning — wrapped in a clean, multi-page **Streamlit** UI.

> Originally a Colab notebook. Refactored into a production-style project
> with a reproducible training pipeline, saved model artifacts, and a
> deployable web app.

---

## ✨ Live demo

The Streamlit app has five pages:

| Page | What it does |
|---|---|
| 🏠 **Home** | Project overview, headline metrics, emotion cards |
| 📦 **Data Explorer** | Browse the 16,000-row dataset, class distribution, length stats, keyword search |
| 📊 **Model Performance** | Compare the 3 trained models, view the confusion matrix and per-class report |
| 💬 **Live Predictor** | Type any sentence → predicted emotion with confidence scores |
| ℹ️ **About** | Pipeline write-up and instructions to run locally |

---

## 📊 Results

| Model | Vectorizer | Accuracy | F1 (macro) |
|---|---|---:|---:|
| Multinomial Naive Bayes | Bag-of-Words | 0.7803 | 0.6307 |
| Multinomial Naive Bayes | TF-IDF | 0.6706 | 0.4181 |
| **Logistic Regression** | **TF-IDF** | **0.8638** | **0.8144** |

The best model (Logistic Regression + TF-IDF) is bundled in `models/` so the
app loads instantly — no retraining required.

---

## 🏗️ Project structure

```
nlp-emotion-app/
├── app.py                       # Streamlit entry point
├── data/
│   └── train.txt                # 16,000-row emotion dataset
├── models/
│   ├── best_model.joblib        # TF-IDF + LogisticRegression pipeline
│   ├── best_vectorizer.joblib
│   ├── best_classifier.joblib
│   ├── confusion_matrix.png
│   ├── label_map.json
│   ├── label_map_reverse.json
│   └── metrics.json
├── src/
│   ├── preprocess.py            # Mirrors the Colab notebook cleaning
│   └── train.py                 # Trains all 3 models, saves the best
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🚀 Run it locally

```bash
# 1. clone
git clone https://github.com/yashitarora/nlp-emotion-app
cd nlp-emotion-app

# 2. virtualenv
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 3. install
pip install -r requirements.txt

# 4. (optional) retrain
python src/train.py

# 5. launch
streamlit run app.py
```

The app will open at <http://localhost:8501>.

---

## 🔬 Pipeline

1. **Load** `train.txt` (text;emotion, 16 000 rows)
2. **Clean** — lowercase, drop punctuation, digits, non-ASCII (emojis)
3. **Stopword removal** with NLTK
4. **Vectorize** with BoW (CountVectorizer) and TF-IDF
5. **Train** MultinomialNB × {BoW, TF-IDF} and LogisticRegression × TF-IDF
6. **Evaluate** on a stratified 20% test split
7. **Persist** the best pipeline to `models/best_model.joblib`

---

## 🛠️ Tech stack

- **Python 3.10+**
- **scikit-learn** — model training & evaluation
- **NLTK** — stopword list
- **pandas / NumPy** — data wrangling
- **Streamlit** — web UI
- **matplotlib / seaborn** — confusion matrix plot

---

## 📜 License

Released under the [MIT License](LICENSE). Feel free to fork, learn from, and
build on top of it.

---

## 👤 Author

**Yashit Arora** — built as part of an NLP coursework project.
Suggestions and pull requests welcome 🙌
