"""
Downloads and standardizes Hinglish/code-mixed text data into data/raw/
and creates a clean stratified train/val/test split in data/processed/.
"""
from pathlib import Path
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def fetch_hinglish_sentiment() -> pd.DataFrame:
    """
    Loads code-mixed Hinglish sentiment data from Hugging Face.
    Maps labels into a unified routing/urgency schema:
      0 -> positive_or_general
      1 -> neutral_inquiry
      2 -> negative_complaint
    """
    print("Downloading Hinglish dataset from Hugging Face...")
    ds = load_dataset("ai4bharat/IndicSentiment", "translation-hi", split="validation+test", trust_remote_code=True)

    rows = []
    label_map = {"Positive": 0, "Neutral": 1, "Negative": 2}
    for item in ds:
        text = str(item.get("INDIC REVIEW", "")).strip()
        label_str = item.get("LABEL", "Neutral")
        if text and label_str in label_map:
            rows.append({
                "text": text,
                "label": label_map[label_str],
                "label_name": label_str.lower(),
                "source": "indicsentiment_hi"
            })

    df = pd.DataFrame(rows)
    return df


def save_splits(df: pd.DataFrame) -> None:
    df.to_csv(RAW_DIR / "hinglish_combined.csv", index=False)

    # Stratified split: 70% train, 15% val, 15% test
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=42, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_df["label"]
    )

    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    print(f"Saved splits -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")


if __name__ == "__main__":
    data = fetch_hinglish_sentiment()
    # Quick deduplication before splitting to prevent leakage
    data = data.drop_duplicates(subset=["text"]).reset_index(drop=True)
    save_splits(data)