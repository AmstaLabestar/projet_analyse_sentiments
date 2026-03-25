import os

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, "../../"))
INPUT_CLEAN_FILE = os.path.join(ROOT_DIR, "data", "processed", "preprocessed_dataset.csv")
OUTPUT_ANNOTATED_FILE = os.path.join(ROOT_DIR, "data", "processed", "annotated_sentiment_data.csv")
MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"


def main():
    print(f"Chargement du modele : {MODEL_NAME}...")
    device = 0 if torch.cuda.is_available() else -1

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model=model,
        tokenizer=tokenizer,
        framework="pt",
        device=device,
    )

    df_clean = pd.read_csv(INPUT_CLEAN_FILE)
    texts_to_analyze = df_clean["clean_text"].fillna("").astype(str).tolist()
    if not texts_to_analyze:
        raise ValueError("Aucun texte a annoter dans le dataset pretraite.")

    print(f"Annotation de {len(texts_to_analyze)} avis...")
    results = []
    batch_size = 32
    for start in range(0, len(texts_to_analyze), batch_size):
        batch = texts_to_analyze[start : start + batch_size]
        results.extend(sentiment_pipeline(batch))

    df_clean["model_label"] = [res["label"] for res in results]
    df_clean["Sentiment_Score"] = [res["score"] for res in results]

    sentiment_mapping = {
        "LABEL_0": "negative",
        "LABEL_1": "neutral",
        "LABEL_2": "positive",
    }
    df_clean["Sentiment"] = df_clean["model_label"].replace(sentiment_mapping)

    os.makedirs(os.path.dirname(OUTPUT_ANNOTATED_FILE), exist_ok=True)
    output_columns = [
        column
        for column in ["text", "clean_text", "sentiment", "source", "author", "published_at", "Sentiment", "Sentiment_Score"]
        if column in df_clean.columns
    ]
    df_clean[output_columns].to_csv(OUTPUT_ANNOTATED_FILE, index=False, encoding="utf-8")

    print(f"Dataset annote sauvegarde dans : {OUTPUT_ANNOTATED_FILE}")
    print(df_clean[output_columns].head())


if __name__ == "__main__":
    main()
