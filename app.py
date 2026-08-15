"""Flask server for the local intelligent customer-support chatbot."""

import json
import random
import re
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request, session

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "chatbot_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "vectorizer.pkl"
INTENTS_PATH = BASE_DIR / "intents.json"
CONFIDENCE_THRESHOLD = 0.50

app = Flask(__name__)
# For a production app, set this from an environment variable. It only signs local sessions here.
app.secret_key = "local-development-chatbot-secret"


def preprocess_text(text: str) -> str:
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def load_resources():
    """Load the trained classifier, vectorizer, responses, and fallback messages."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        raise FileNotFoundError("Model files are missing. Run 'python train.py' first.")
    with INTENTS_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)
    responses = {item["tag"]: item["responses"] for item in data["intents"]}
    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH), responses, data["fallback_responses"]


model, vectorizer, RESPONSES, FALLBACK_RESPONSES = load_resources()


def predict_intent(message: str):
    """Return the predicted tag and probability for a user message."""
    features = vectorizer.transform([preprocess_text(message)])
    probabilities = model.predict_proba(features)[0]
    best_index = probabilities.argmax()
    return model.classes_[best_index], float(probabilities[best_index])


def is_order_number(message: str) -> bool:
    """A small rule for the follow-up order-number step."""
    return bool(re.fullmatch(r"\s*#?\d{4,}\s*", message))


@app.route("/")
def index():
    return render_template("index.html")


@app.post("/chat")
def chat():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    if not message:
        return jsonify({"response": "Please type a message so I can help.", "intent": None, "confidence": 0}), 400

    # If the previous turn asked for an order number, retain that context in the session.
    active_context = session.get("context")
    if active_context in {"order_status", "cancel_order", "refund"} and is_order_number(message):
        session.pop("context", None)
        action = {
            "order_status": "I have noted order #{number}. In a real store, I would now look up its latest status.",
            "cancel_order": "I have noted order #{number}. In a real store, I would now check whether it can still be cancelled.",
            "refund": "I have noted order #{number}. Please also tell me why you would like a refund."
        }
        return jsonify({"response": action[active_context].format(number=message.lstrip("#")), "intent": active_context, "confidence": 1.0})

    intent, confidence = predict_intent(message)
    if confidence < CONFIDENCE_THRESHOLD:
        session.pop("context", None)
        return jsonify({"response": random.choice(FALLBACK_RESPONSES), "intent": "fallback", "confidence": round(confidence, 2)})

    # Store only a small, short-lived conversational topic in the signed Flask session.
    if intent in {"order_status", "cancel_order", "refund"}:
        session["context"] = intent
    elif intent not in {"greeting", "thank_you"}:
        session.pop("context", None)

    return jsonify({"response": random.choice(RESPONSES[intent]), "intent": intent, "confidence": round(confidence, 2)})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
