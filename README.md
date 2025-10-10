# 🎓 Analyse de Sentiments — Université Virtuelle du Burkina Faso (UVBF)

> Un projet d’ingénierie visant à analyser automatiquement les avis des étudiants sur l’Université Virtuelle du Burkina Faso (UVBF) à l’aide de techniques de **NLP (Natural Language Processing)** et de **Machine Learning**.

---

## 🧠 Objectif du projet

Les étudiants de l’UVBF partagent régulièrement leurs ressentis sur les réseaux sociaux : satisfaction, retards, problèmes de connexion, ou appréciation des formations.  
Ce projet vise à **analyser automatiquement ces avis** pour déterminer s’ils sont **positifs**, **négatifs** ou **neutres**.

### 🎯 Objectifs spécifiques :
- Collecter les avis publiés sur Facebook et d’autres sources.
- Nettoyer et prétraiter les textes.
- Annoter automatiquement les sentiments.
- Entraîner plusieurs modèles de machine learning.
- Identifier le meilleur modèle de classification.
- Visualiser les tendances et mots dominants.

---

## 🏗️ Architecture du projet

sentiment-analysis-uvbf/
├── data/
│ ├── raw/ # Données brutes collectées
│ ├── processed/ # Données nettoyées et annotées
├── models/ # Modèles entraînés et encoders sauvegardés
├── src/
│ ├── App/ # Application Streamlit (à venir)
│ ├── preprocessing/ # Scripts de nettoyage et d’annotation
│ |── scrap/ # Script de scraping Facebook
│ ├── training/ # Entraînement des modèles
│ ├── prediction/ # Prédiction sur de nouveaux avis
│ │── vectorisation/ # Gestion du TF-IDF et pipeline
│ ├── visualisation/ # Visualisation des résultats
└── README.md


---

## ⚙️ Installation et configuration

### 1️⃣ Cloner le dépôt
```bash
git clone https://github.com/votre-compte/sentiment-analysis-uvbf.git
cd sentiment-analysis-uvbf

python -m venv env
env\Scripts\activate  # sous Windows
pip install -r requirements.txt

python -m spacy download fr_core_news_sm


💻 Étapes principales du projet
🕸️ 1. Collecte des données (Scraping)

Fichier : src/preprocessing/scrap/fb_scraper.py

Utilise Selenium WebDriver pour naviguer automatiquement sur Facebook.

Récupère les publications du compte officiel UVBF.

Sauvegarde les données dans data/raw/fb_selenium_posts.csv.

⚠️ Si le scraping est bloqué, un formulaire complémentaire a été utilisé pour recueillir manuellement des avis réels d’étudiants.

🧹 2. Prétraitement des textes

Fichier : src/preprocessing/text_cleaner.py

Nettoyage : suppression des caractères spéciaux, des stopwords et mise en minuscules.

Lemmatisation avec spaCy (fr_core_news_sm).

Sauvegarde des textes nettoyés dans data/processed/facebook_posts_clean.csv.

🤖 3. Annotation automatique

Fichier : src/preprocessing/annotate_sentiment.py

Utilise le modèle tblard/tf-allocine (BERT francophone).

Associe chaque texte à un label : positive, negative ou neutral.

Produit un jeu de données annoté prêt pour l’entraînement.

🧩 4. Entraînement des modèles

Fichier : src/training/train_models.py

Plusieurs algorithmes ont été testés :

Modèle	Accuracy	F1-Score
Logistic Regression	0.63	0.62
Naive Bayes	0.58	0.53
SVM (LinearSVC)	0.63	0.65
Random Forest	0.84	0.82

🏆 Meilleur modèle : Random Forest
Sauvegardé dans models/best_pipeline.pkl

🔍 5. Prédiction sur de nouveaux avis

Fichier : src/prediction/predict.py

Mode interactif :
python predict.py


💬 Exemple :
les cours sont flexibles c’est super → positive (0.56)

Mode CSV :
python predict.py ../preprocessing/facebook_posts_clean.csv


Les résultats sont sauvegardés dans facebook_posts_clean_predicted.csv.

Distribution obtenue :

negative : 47
positive : 42
neutral  : 5

📊 6. Visualisation des résultats

Fichier : src/visualisation/plot_results.py

Génère un Countplot des sentiments prédits.

Crée des nuages de mots pour chaque catégorie :

🟥 Négatif : retard, connexion, wifi, cours

🟩 Positif : accessible, formation, opportunité, apprentissage

Les graphiques sont sauvegardés dans le dossier visualisation/outputs/.

🧩 7. Difficultés rencontrées

🔒 Accès restreint à Facebook : contourné avec Selenium WebDriver et collecte manuelle.

🧠 Analyse de texte en français : peu de jeux de données francophones, vocabulaire hétérogène.

⚖️ Déséquilibre des classes : majorité de textes négatifs → tendance du modèle à prédire “negative”.

🚀 Améliorations futures

Fine-tuning d’un modèle CamemBERT sur le corpus UVBF.

Ajout d’une interface Streamlit pour interagir avec les prédictions.

Automatisation continue du scraping via des API publiques.

Enrichissement du jeu de données avec plus d’avis équilibrés.

Intégration à une dashboard web (Flask ou Django + React).

📚 Technologies utilisées
Catégorie	Technologies
Langage	Python 3.11
NLP	spaCy, Transformers
Machine Learning	scikit-learn
Visualisation	Matplotlib, Seaborn, WordCloud
Scraping	Selenium, BeautifulSoup
Stockage	CSV, Joblib
Application	Streamlit (en développement)
👨‍💻 Auteurs

Bikienga Hamza, Kassongo Moussa, Maranga Nematou
Étudiants en Génie Logiciel, Université Virtuelle du Burkina Faso (UVBF)
📅 Projet réalisé en Octobre 2025

🪪 Licence

Ce projet est librement réutilisable à des fins éducatives et de recherche.
Toute reproduction doit citer les auteurs et l’Université Virtuelle du Burkina Faso.

💬 Citation suggérée :

Bikienga H., Kassongo M., Maranga N. (2025).
Analyse automatique de sentiments des avis étudiants sur l’Université Virtuelle du Burkina Faso (UVBF).
Projet d’ingénierie — Filière Génie Logiciel, UVBF.