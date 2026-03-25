import os
import sys

import joblib
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, "../../"))
PIPELINE_PATH = os.path.join(ROOT_DIR, "models", "best_pipeline.pkl")
ENCODER_PATH = os.path.join(ROOT_DIR, "models", "label_encoder.pkl")


print("Chargement du pipeline et du label encoder...")
pipeline = joblib.load(PIPELINE_PATH)
label_encoder = joblib.load(ENCODER_PATH)


def predict_text(texts):
    preds = pipeline.predict(texts)
    labels = label_encoder.inverse_transform(preds)

    if hasattr(pipeline.named_steps["clf"], "predict_proba"):
        probs = pipeline.named_steps["clf"].predict_proba(
            pipeline.named_steps["tfidf"].transform(texts)
        )
        confidences = probs.max(axis=1)
    else:
        confidences = [None] * len(labels)

    return list(zip(labels, confidences))


def predict_from_csv(csv_path, text_column="text"):
    if not os.path.exists(csv_path):
        print(f"Fichier introuvable : {csv_path}")
        return

    df = pd.read_csv(csv_path)
    if text_column not in df.columns:
        print(f"La colonne '{text_column}' n'existe pas dans {csv_path}")
        return

    labels_conf = predict_text(df[text_column].astype(str).tolist())
    df["Predicted_Sentiment"] = [lc[0] for lc in labels_conf]
    df["Confidence"] = [lc[1] for lc in labels_conf]

    output_file = csv_path.replace(".csv", "_predicted.csv")
    df.to_csv(output_file, index=False, encoding="utf-8")
    print(f"Resultats sauvegardes dans : {output_file}")
    print(df[[text_column, "Predicted_Sentiment", "Confidence"]].head())
    print("\nDistribution des sentiments predits :")
    print(df["Predicted_Sentiment"].value_counts())


if __name__ == "__main__":
    if len(sys.argv) == 1:
        while True:
            user_input = input("\nEntrez un texte (ou 'quit' pour sortir) : ")
            if user_input.lower() in ["quit", "exit"]:
                break
            label, confidence = predict_text([user_input])[0]
            if confidence is not None:
                print(f"Sentiment predit: {label} (confiance: {confidence:.2f})")
            else:
                print(f"Sentiment predit: {label}")
    elif len(sys.argv) == 2:
        argument = sys.argv[1]
        if argument.lower().endswith(".csv"):
            predict_from_csv(argument)
        else:
            label, confidence = predict_text([argument])[0]
            if confidence is not None:
                print(f"Sentiment predit: {label} (confiance: {confidence:.2f})")
            else:
                print(f"Sentiment predit: {label}")
    else:
        print("Utilisation :")
        print("  python predict.py")
        print("  python predict.py fichier.csv")
        print('  python predict.py "votre texte"')
