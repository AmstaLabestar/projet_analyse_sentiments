import os

import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, "../../"))
INPUT_FILE = os.path.join(ROOT_DIR, "data", "raw", "collecte.csv")
OUTPUT_FILE = os.path.join(ROOT_DIR, "data", "processed", "collecte_normalized.csv")


def main():
    df = pd.read_csv(INPUT_FILE)
    df.columns = [
        "timestamp",
        "positive_feedback",
        "negative_feedback",
    ]

    normalized = pd.concat(
        [
            df[["timestamp", "positive_feedback"]]
            .rename(columns={"positive_feedback": "text"})
            .assign(sentiment="positif"),
            df[["timestamp", "negative_feedback"]]
            .rename(columns={"negative_feedback": "text"})
            .assign(sentiment="negatif"),
        ],
        ignore_index=True,
    )

    normalized["text"] = normalized["text"].fillna("").astype(str).str.strip()
    normalized = normalized[normalized["text"] != ""].copy()

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    normalized.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(f"Collecte normalisee sauvegardee dans : {OUTPUT_FILE}")
    print(f"Nombre de lignes : {len(normalized)}")


if __name__ == "__main__":
    main()
