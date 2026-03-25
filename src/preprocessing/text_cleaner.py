import os
import re
import unicodedata

import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, "../../"))
RAW_SOCIAL_FILE = os.path.join(ROOT_DIR, "data", "raw", "csv.csv")
RAW_FORM_FILE = os.path.join(ROOT_DIR, "data", "raw", "collecte.csv")
OUTPUT_FILE = os.path.join(ROOT_DIR, "data", "processed", "preprocessed_dataset.csv")

FORM_COLUMNS = [
    "Timestamp",
    "Qu'est-ce que vous appreciez le plus a l'UV-BF ?",
    "Quelles sont les principales difficultes ou aspects negatifs que vous rencontrez a l'UV-BF ?",
]
SOCIAL_COLUMNS = ["id", "auteur", "filiere", "date_publication", "avis", "sentiment", "note_sur_5"]


def strip_accents(text):
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def normalize_columns(columns):
    normalized = []
    for column in columns:
        column = strip_accents(str(column)).lower().strip()
        column = re.sub(r"[^a-z0-9]+", "_", column).strip("_")
        normalized.append(column)
    return normalized


def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"#\w+|@\w+", " ", text)
    text = re.sub(r"[^a-z0-9àâçéèêëîïôûùüÿñæœ\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_social_reviews():
    df = pd.read_csv(RAW_SOCIAL_FILE)
    df.columns = normalize_columns(df.columns)
    expected = normalize_columns(SOCIAL_COLUMNS)
    missing = sorted(set(expected) - set(df.columns))
    if missing:
        raise ValueError(f"Colonnes manquantes dans {RAW_SOCIAL_FILE}: {missing}")

    social_df = df.rename(
        columns={
            "auteur": "author",
            "date_publication": "published_at",
            "avis": "text",
        }
    )
    social_df["source"] = "social_review"
    social_df["clean_text"] = social_df["text"].apply(clean_text)
    return social_df[
        ["text", "clean_text", "sentiment", "source", "author", "published_at"]
    ]


def load_form_reviews():
    df = pd.read_csv(RAW_FORM_FILE)
    df.columns = normalize_columns(df.columns)

    positive_col = "qu_est_ce_que_vous_appreciez_le_plus_a_l_uv_bf"
    negative_col = "quelles_sont_les_principales_difficultes_ou_aspects_negatifs_que_vous_rencontrez_a_l_uv_bf"
    timestamp_col = "timestamp"

    required_columns = {positive_col, negative_col, timestamp_col}
    missing = sorted(required_columns - set(df.columns))
    if missing:
        raise ValueError(f"Colonnes manquantes dans {RAW_FORM_FILE}: {missing}")

    positive_df = df[[timestamp_col, positive_col]].copy()
    positive_df = positive_df.rename(columns={timestamp_col: "published_at", positive_col: "text"})
    positive_df["sentiment"] = "positif"

    negative_df = df[[timestamp_col, negative_col]].copy()
    negative_df = negative_df.rename(columns={timestamp_col: "published_at", negative_col: "text"})
    negative_df["sentiment"] = "negatif"

    form_df = pd.concat([positive_df, negative_df], ignore_index=True)
    form_df["text"] = form_df["text"].fillna("").astype(str).str.strip()
    form_df = form_df[form_df["text"] != ""].copy()
    form_df["source"] = "form_review"
    form_df["author"] = "anonymous"
    form_df["clean_text"] = form_df["text"].apply(clean_text)
    form_df = form_df[form_df["clean_text"] != ""].copy()
    return form_df[
        ["text", "clean_text", "sentiment", "source", "author", "published_at"]
    ]


def main():
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    social_df = load_social_reviews()
    form_df = load_form_reviews()

    final_df = pd.concat([social_df, form_df], ignore_index=True)
    final_df = final_df.drop_duplicates(subset=["text", "sentiment"]).reset_index(drop=True)
    final_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(f"Dataset pretraite sauvegarde dans : {OUTPUT_FILE}")
    print(f"Nombre total de lignes : {len(final_df)}")
    print(final_df.head())


if __name__ == "__main__":
    main()
