import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, "../../"))
INPUT_LABELS = os.path.join(ROOT_DIR, "data", "processed", "annotated_sentiment_data.csv")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
OUTPUT_PIPELINE = os.path.join(MODELS_DIR, "best_pipeline.pkl")
OUTPUT_LABEL_ENCODER = os.path.join(MODELS_DIR, "label_encoder.pkl")


def main():
    print(f"Chargement des labels depuis {INPUT_LABELS}...")
    df = pd.read_csv(INPUT_LABELS)
    texts = df["text"].astype(str)
    y = df["Sentiment"]

    os.makedirs(MODELS_DIR, exist_ok=True)

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    joblib.dump(le, OUTPUT_LABEL_ENCODER)
    print(f"Label encoder sauvegarde : {OUTPUT_LABEL_ENCODER}")
    print(f"Distribution des labels : {pd.Series(y_encoded).value_counts().to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(
        texts, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    print(f"Taille du jeu d'entrainement : {len(X_train)} avis")
    print(f"Taille du jeu de test : {len(X_test)} avis")

    class_weights = dict(
        enumerate(
            compute_class_weight(
                class_weight="balanced", classes=np.unique(y_encoded), y=y_encoded
            )
        )
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight=class_weights, random_state=42
        ),
        "Naive Bayes": MultinomialNB(),
        "SVM (LinearSVC)": LinearSVC(
            random_state=42, dual=False, class_weight=class_weights
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight=class_weights
        ),
    }

    results = {}
    best_pipeline = None
    best_score = 0.0

    for name, model in models.items():
        print(f"\nEntrainement du modele : {name}")
        pipeline = Pipeline(
            [("tfidf", TfidfVectorizer(max_features=5000)), ("clf", model)]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        results[name] = {"accuracy": acc, "f1": f1}

        print(classification_report(y_test, y_pred, target_names=le.classes_))
        print(f"Accuracy: {acc:.2f} | F1-score (weighted): {f1:.2f}")

        if f1 > best_score:
            best_score = f1
            best_pipeline = pipeline

    print("\nResume des performances :")
    for name, score in results.items():
        print(f"{name}: Accuracy={score['accuracy']:.2f}, F1={score['f1']:.2f}")

    if best_pipeline is not None:
        joblib.dump(best_pipeline, OUTPUT_PIPELINE)
        print(f"Meilleur pipeline sauvegarde : {OUTPUT_PIPELINE} (F1-score: {best_score:.2f})")


if __name__ == "__main__":
    main()
