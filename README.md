# Intelligent Customer Support Chatbot

A small customer-support chatbot that runs entirely on your computer. It uses a locally trained scikit-learn classifier—no API keys, cloud services, database, internet connection, or large-language-model downloads are required.

## Technologies

- Python 3 and Flask
- scikit-learn: TF-IDF Vectorizer and Logistic Regression
- HTML, CSS, and JavaScript
- JSON for all intent examples and responses

## Install and run

Open a terminal in this project folder and run:

```bash
pip install -r requirements.txt
python train.py
python app.py
```

Then visit [http://127.0.0.1:5000](http://127.0.0.1:5000).

The model files are created automatically in `models/` when `train.py` runs. Run the training script again whenever you change `intents.json`.

## How it works

`intents.json` lists named intents such as `order_status`, their sample phrases, and possible replies. Training cleans each sample by lowercasing it and removing punctuation. TF-IDF converts the words and short phrases into numbers, then Logistic Regression learns which intent those features represent.

When you send a chat message, Flask applies the same cleaning, gets class probabilities from the model, and returns a random response for the highest-probability intent. If its confidence is below `0.50`, it uses a fallback response instead.

For order-status, cancellation, and refunds, the app stores a short context value in the Flask session. If the bot has asked for an order number and the next message is a number (for example `12345`), it understands it as the requested follow-up. This demo intentionally does not look up real orders.

## Example conversations

```text
You: Where is my order?
Bot: Sure. What is your order number?
You: 12345
Bot: I have noted order #12345. In a real store, I would now look up its latest status.

You: My payment was declined
Bot: Sorry you are having payment trouble. Please check your card details and try again, or use another payment method.
```

## Evaluate the model

Run this optional command after installing dependencies:

```bash
python evaluate.py
```

It makes a reproducible train/test split and prints accuracy, precision, recall, F1-score, and a confusion matrix. Since this is a deliberately small beginner dataset, evaluation scores can vary substantially if you add or remove examples.

## Add a new intent

1. Add an object to the `intents` array in `intents.json` with a unique `tag`, several `patterns`, and one or more `responses`.
2. Add a good mix of realistic wording to the patterns.
3. Run `python train.py` again.
4. Restart `python app.py` if it is already running.

Keep the intent tags and response lists simple. No code changes are required for a normal new intent.
