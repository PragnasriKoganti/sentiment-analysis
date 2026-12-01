"""
Step 2: Data Preprocessing
Reads the FastText-format Amazon Reviews dataset (train.ft.txt / test.ft.txt),
parses labels + text, and saves clean CSV files for training.
"""

import pandas as pd
import re
import os

# ---- CONFIG ----
DATA_DIR = "data"
TRAIN_FILE = os.path.join(DATA_DIR, "train.ft.txt")
TEST_FILE = os.path.join(DATA_DIR, "test.ft.txt")

# How many rows to sample (keep small so training is fast on CPU/laptop)
TRAIN_SAMPLE_SIZE = 20000
TEST_SAMPLE_SIZE = 4000


def parse_fasttext_line(line: str):
    """
    Each line looks like:
    __label__2 This product is amazing, works perfectly!
    __label__1 -> negative (0)
    __label__2 -> positive (1)
    """
    line = line.strip()
    if not line:
        return None, None

    label_str, text = line.split(" ", 1)
    label = 0 if label_str == "__label__1" else 1

    # basic cleanup
    text = re.sub(r"\s+", " ", text).strip()
    return label, text


def load_fasttext_file(filepath: str, sample_size: int) -> pd.DataFrame:
    labels, texts = [], []

    with open(filepath, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if len(labels) >= sample_size:
                break
            label, text = parse_fasttext_line(line)
            if label is not None:
                labels.append(label)
                texts.append(text)

    df = pd.DataFrame({"text": texts, "label": labels})
    return df


def main():
    print("Loading and parsing train file...")
    train_df = load_fasttext_file(TRAIN_FILE, TRAIN_SAMPLE_SIZE)

    print("Loading and parsing test file...")
    test_df = load_fasttext_file(TEST_FILE, TEST_SAMPLE_SIZE)

    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")
    print("\nLabel distribution (train):")
    print(train_df["label"].value_counts())

    # Save clean CSVs
    train_df.to_csv(os.path.join(DATA_DIR, "train_clean.csv"), index=False)
    test_df.to_csv(os.path.join(DATA_DIR, "test_clean.csv"), index=False)

    print("\nSaved: data/train_clean.csv and data/test_clean.csv")
    print("\nSample rows:")
    print(train_df.head(5))


if __name__ == "__main__":
    main()