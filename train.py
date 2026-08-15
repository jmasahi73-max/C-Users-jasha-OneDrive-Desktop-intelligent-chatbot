"""Train and save the local customer-support intent classifier."""

import json
import re
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parent
INTENTS_FILE = BASE_DIR / "intents.json"
MODELS_DIR = BASE_DIR / "models"


def preprocess_text(text: str) -> str:
    """Lowercase text and remove punctuation not useful for intent matching."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_training_data():
    """Read patterns and their intent tags from intents.json."""
    with INTENTS_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    texts, labels = [], []
    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            texts.append(preprocess_text(pattern))
            labels.append(intent["tag"])
    return texts, labels


def main():
    print("Loading intent examples...", flush=True)
    texts, labels = load_training_data()

    # TF-IDF turns cleaned phrases into numerical word features.
    print("Creating TF-IDF features...", flush=True)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    features = vectorizer.fit_transform(texts)

    # Logistic Regression predicts the most likely intent from those features.
    print("Training Logistic Regression model...", flush=True)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(features, labels)

    print("Saving model files...", flush=True)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODELS_DIR / "chatbot_model.pkl")
    joblib.dump(vectorizer, MODELS_DIR / "vectorizer.pkl")

    print(f"Training complete: {len(texts)} examples across {len(set(labels))} intents.")
    print(f"Saved model files in: {MODELS_DIR}")


if __name__ == "__main__":
    main()
