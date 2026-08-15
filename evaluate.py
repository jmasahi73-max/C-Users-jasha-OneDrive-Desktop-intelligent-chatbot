"""Evaluate the intent classifier using a reproducible hold-out split."""

from train import load_training_data
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


def main():
    texts, labels = load_training_data()
    # Stratification makes every intent appear in both splits.
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.30, random_state=42, stratify=labels
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    x_train_features = vectorizer.fit_transform(x_train)
    x_test_features = vectorizer.transform(x_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(x_train_features, y_train)
    predictions = model.predict(x_test_features)

    print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}\n")
    print("Precision, recall, and F1-score:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix (rows = actual, columns = predicted):")
    print("Labels:", ", ".join(model.classes_))
    print(confusion_matrix(y_test, predictions, labels=model.classes_))


if __name__ == "__main__":
    main()
