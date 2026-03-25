import os
from io import StringIO

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from wordcloud import WordCloud


st.set_page_config(
    page_title="Analyse de Sentiment UVBF",
    page_icon="UVBF",
    layout="wide",
)

st.title("Application d'analyse de sentiments - UVBF")
st.markdown(
    """
    Cette application permet d'analyser des avis etudiant en texte libre
    ou a partir d'un fichier CSV contenant une colonne `text`.
    """
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, "../../"))
MODEL_PATH = os.path.join(ROOT_DIR, "models", "best_pipeline.pkl")
ENCODER_PATH = os.path.join(ROOT_DIR, "models", "label_encoder.pkl")


@st.cache_resource
def load_resources():
    try:
        model = joblib.load(MODEL_PATH)
        encoder = joblib.load(ENCODER_PATH)
        return model, encoder
    except Exception as exc:
        st.error(f"Erreur lors du chargement du modele : {exc}")
        st.stop()


def clean_text(text):
    return str(text).lower().strip()


model, encoder = load_resources()
st.sidebar.success("Modele charge avec succes")

st.subheader("Predire le sentiment d'un texte")
user_text = st.text_area(
    "Entrez un texte ici :",
    placeholder="Ex: Les cours sont bien organises cette annee...",
)

if st.button("Analyser le sentiment"):
    if user_text.strip():
        cleaned = clean_text(user_text)
        pred = model.predict([cleaned])[0]
        sentiment = encoder.inverse_transform([pred])[0]

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba([cleaned])[0]
            confiance = round(max(proba) * 100, 2)
            st.success(f"Resultat : {sentiment.upper()} ({confiance}% de confiance)")
        else:
            st.success(f"Resultat : {sentiment.upper()}")
    else:
        st.warning("Veuillez entrer un texte avant d'analyser.")

st.divider()

st.subheader("Analyse d'un fichier CSV")
uploaded_file = st.file_uploader(
    "Televersez un fichier CSV contenant une colonne 'text'",
    type=["csv"],
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        if "text" not in df.columns:
            st.error("Le fichier doit contenir une colonne nommee 'text'.")
        else:
            st.success(f"Fichier charge : {uploaded_file.name}")
            df["text"] = df["text"].astype(str).apply(clean_text)
            preds = model.predict(df["text"])
            df["Predicted_Sentiment"] = encoder.inverse_transform(preds)

            st.dataframe(df.head(), use_container_width=True)

            csv_buffer = StringIO()
            df.to_csv(csv_buffer, index=False)
            st.download_button(
                label="Telecharger le fichier annote",
                data=csv_buffer.getvalue(),
                file_name="sentiment_predictions.csv",
                mime="text/csv",
            )

            st.subheader("Repartition des sentiments predits")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.countplot(
                data=df,
                x="Predicted_Sentiment",
                order=df["Predicted_Sentiment"].value_counts().index,
                palette="viridis",
                ax=ax,
            )
            ax.set_title("Distribution des sentiments predits")
            ax.set_xlabel("Sentiment")
            ax.set_ylabel("Nombre d'avis")
            st.pyplot(fig)

            st.subheader("Exemples d'avis par sentiment")
            sentiment_choice = st.selectbox(
                "Choisir un sentiment a afficher :",
                df["Predicted_Sentiment"].unique(),
            )
            examples = df[df["Predicted_Sentiment"] == sentiment_choice]["text"].head(5)
            for i, example in enumerate(examples, start=1):
                st.write(f"{i}. {example}")

            st.subheader("Nuages de mots par sentiment")
            for sentiment in df["Predicted_Sentiment"].unique():
                text = " ".join(
                    df[df["Predicted_Sentiment"] == sentiment]["text"].astype(str)
                )
                if text.strip():
                    wc = WordCloud(
                        width=800, height=400, background_color="white"
                    ).generate(text)
                    st.write(sentiment)
                    st.image(wc.to_array(), use_container_width=True)
    except Exception as exc:
        st.error(f"Erreur lors de l'analyse du fichier : {exc}")
