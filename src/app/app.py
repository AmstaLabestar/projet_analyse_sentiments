# src/app/app.py
import streamlit as st
import pandas as pd
import joblib
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO
import os

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="Analyse de Sentiment UVBF",
    page_icon="💬",
    layout="wide"
)

st.title("💬 Application d'Analyse de Sentiments - UVBF")
st.markdown(
    """
    Cette application permet d'analyser les **avis des étudiants** (positifs, négatifs ou neutres).  
    Vous pouvez **tester un texte**, ou **analyser un fichier CSV** complet.
    """
)

# --- 1. Chargement des ressources ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "../training//best_pipeline.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "../training/label_encoder.pkl")


@st.cache_resource
def load_resources():
    """Charge le modèle et l'encodeur, avec gestion d'erreur."""
    try:
        model = joblib.load(MODEL_PATH)
        encoder = joblib.load(ENCODER_PATH)
        return model, encoder
    except Exception as e:
        st.error(f"⚠️ Erreur lors du chargement du modèle : {e}")
        st.stop()


model, encoder = load_resources()
st.sidebar.success("✅ Modèle chargé avec succès")

# --- Fonction de nettoyage de texte ---
def clean_text(text):
    return str(text).lower().strip()

# --- 2. Prédiction sur un texte unique ---
st.subheader("🔹 Prédire le sentiment d’un texte")

user_text = st.text_area(
    "Entrez un texte ici :",
    placeholder="Ex: Les cours sont bien organisés cette année..."
)

if st.button("Analyser le sentiment"):
    if user_text.strip():
        cleaned = clean_text(user_text)
        pred = model.predict([cleaned])[0]
        sentiment = encoder.inverse_transform([pred])[0]

        # Si le modèle supporte predict_proba()
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba([cleaned])[0]
            confiance = round(max(proba) * 100, 2)
            st.success(f"**Résultat : {sentiment.upper()}** 🧠 ({confiance}% de confiance)")
        else:
            st.success(f"**Résultat : {sentiment.upper()}** 🧠")

    else:
        st.warning("Veuillez entrer un texte avant d'analyser.")

st.divider()

# --- 3. Prédiction sur un fichier CSV ---
st.subheader("📂 Analyse d’un fichier CSV")

uploaded_file = st.file_uploader(
    "Téléversez un fichier CSV contenant une colonne 'text'",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        if "text" not in df.columns:
            st.error("❌ Le fichier doit contenir une colonne nommée 'text'.")
        else:
            st.success(f"✅ Fichier chargé : **{uploaded_file.name}**")

            df["text"] = df["text"].astype(str).apply(clean_text)
            preds = model.predict(df["text"])
            df["Predicted_Sentiment"] = encoder.inverse_transform(preds)

            # Affichage d'un aperçu
            st.dataframe(df.head(), use_container_width=True)

            # Téléchargement du fichier avec prédictions
            csv_buffer = StringIO()
            df.to_csv(csv_buffer, index=False)
            st.download_button(
                label="⬇️ Télécharger le fichier annoté",
                data=csv_buffer.getvalue(),
                file_name="sentiment_predictions.csv",
                mime="text/csv"
            )

            # --- Graphique de répartition ---
            st.subheader("📊 Répartition des sentiments prédits")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.countplot(
                data=df,
                x="Predicted_Sentiment",
                order=df["Predicted_Sentiment"].value_counts().index,
                palette="viridis",
                ax=ax
            )
            ax.set_title("Distribution des sentiments prédits")
            ax.set_xlabel("Sentiment")
            ax.set_ylabel("Nombre d'avis")
            st.pyplot(fig)

            # --- Exemples de textes par sentiment ---
            st.subheader("📝 Exemples d’avis par sentiment")
            sentiment_choice = st.selectbox(
                "Choisir un sentiment à afficher :",
                df["Predicted_Sentiment"].unique()
            )
            examples = df[df["Predicted_Sentiment"] == sentiment_choice]["text"].head(5)
            for i, ex in enumerate(examples, start=1):
                st.write(f"**{i}.** {ex}")

            # --- Nuages de mots ---
            st.subheader("☁️ Nuages de mots par sentiment")
            for sentiment in df["Predicted_Sentiment"].unique():
                text = " ".join(df[df["Predicted_Sentiment"] == sentiment]["text"].astype(str))
                if text.strip():
                    wc = WordCloud(width=800, height=400, background_color="white").generate(text)
                    st.write(f"### {sentiment}")
                    st.image(wc.to_array(), use_container_width=True)

    except Exception as e:
        st.error(f"⚠️ Erreur lors de l'analyse du fichier : {e}")
