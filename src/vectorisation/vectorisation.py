import os

import joblib
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, "../../"))
INPUT_FILE = os.path.join(ROOT_DIR, "data", "processed", "preprocessed_dataset.csv")
OUTPUT_VECTORIZER = os.path.join(ROOT_DIR, "models", "tfidf_vectorizer.pkl")
OUTPUT_MATRIX = os.path.join(ROOT_DIR, "data", "processed", "tfidf_matrix.npz")


def main():
    os.makedirs(os.path.dirname(OUTPUT_VECTORIZER), exist_ok=True)
    os.makedirs(os.path.dirname(OUTPUT_MATRIX), exist_ok=True)

    print(f"Chargement des donnees depuis {INPUT_FILE}...")
    df_clean = pd.read_csv(INPUT_FILE)
    corpus = df_clean["clean_text"].fillna("").astype(str)

    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=5,
        max_features=5000,
    )

    print("Creation de la matrice TF-IDF...")
    tfidf_matrix = vectorizer.fit_transform(corpus)

    joblib.dump(vectorizer, OUTPUT_VECTORIZER)
    save_npz(OUTPUT_MATRIX, tfidf_matrix, compressed=True)

    print(f"Vectorizer sauvegarde : {OUTPUT_VECTORIZER}")
    print(f"Matrice TF-IDF sauvegardee : {OUTPUT_MATRIX}")
    print(f"Dimensions de la matrice : {tfidf_matrix.shape}")


if __name__ == "__main__":
    main()
