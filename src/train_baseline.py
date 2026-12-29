from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline

from src.preprocess import clean_hinglish_text

MODEL_PATH = Path("models/baseline/tfidf_logreg.joblib")
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


def main():
    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/val.csv")

    X_train = train_df["text"].apply(clean_hinglish_text)
    y_train = train_df["label"]
    X_val = val_df["text"].apply(clean_hinglish_text)
    y_val = val_df["label"]

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_val)

    macro_f1 = f1_score(y_val, preds, average="macro")
    print(f"Baseline Validation Macro-F1: {macro_f1:.4f}\n")
    print(classification_report(y_val, preds))

    joblib.dump(pipe, MODEL_PATH)
    print(f"Saved baseline model to {MODEL_PATH}")


if __name__ == "__main__":
    main()