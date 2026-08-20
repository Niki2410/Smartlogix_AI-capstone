
import pandas as pd
import psycopg2
from dotenv import load_dotenv
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

load_dotenv()

DB_CONFIG = dict(
    host=os.getenv("RDS_HOST"),
    port=os.getenv("RDS_PORT", "5432"),
    dbname=os.getenv("RDS_DB_NAME"),
    user=os.getenv("RDS_USER"),
    password=os.getenv("RDS_PASSWORD"),
)


def load_reviews():
    conn = psycopg2.connect(**DB_CONFIG)
    df = pd.read_sql(
        "SELECT review_text, sentiment_label FROM reviews WHERE review_text IS NOT NULL AND sentiment_label IS NOT NULL",
        conn,
    )
    conn.close()
    return df


def main():
    print("Loading reviews from RDS...")
    df = load_reviews()
    print(f"Loaded {len(df)} labeled reviews.")
    print("Label distribution:")
    print(df["sentiment_label"].value_counts())

    X = df["review_text"]
    y = df["sentiment_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\nVectorizing text (TF-IDF)...")
    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training Logistic Regression classifier...")
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n=== Results ===")
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save model + vectorizer for reuse
    with open("sentiment_model.pkl", "wb") as f:
        pickle.dump({"model": model, "vectorizer": vectorizer}, f)
    print("\nModel saved to sentiment_model.pkl")

    # Quick demo on a few examples
    print("\n=== Demo predictions ===")
    sample_reviews = X_test.head(3).tolist()
    sample_preds = model.predict(vectorizer.transform(sample_reviews))
    for text, pred in zip(sample_reviews, sample_preds):
        print(f"  '{text[:80]}...' -> {pred}")


if __name__ == "__main__":
    main()