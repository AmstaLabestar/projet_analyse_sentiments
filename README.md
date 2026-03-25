# Analyse de sentiments UVBF

Projet d'analyse automatique des avis et publications lies a l'Universite Virtuelle du Burkina Faso (UVBF) avec un pipeline NLP/ML simple: nettoyage, annotation, entrainement, prediction et visualisation.

## Etat du projet

Le depot a ete nettoye pour etre plus coherent et plus reproductible, mais il reste encore des scripts exploratoires dans `src/preprocessing/` qui ne doivent pas etre consideres comme la source de verite du pipeline.

Le chemin recommande aujourd'hui est :

1. `src/preprocessing/text_cleaner.py`
2. `src/vectorisation/annotation.py`
3. `src/training/train_models.py`
4. `src/prediction/predict.py`
5. `src/app/app.py`

## Structure utile

```text
data/
  raw/          # donnees brutes
  processed/    # donnees preparees si vous choisissez de les exporter ici
models/         # modeles entraines
src/
  app/          # interface Streamlit
  prediction/   # prediction CLI / CSV
  preprocessing/# nettoyage et preparation
  scraping/     # collecte
  training/     # entrainement
  vectorisation/# annotation et TF-IDF
  visualisation/# graphiques
```

## Installation

```bash
python -m venv env
env\Scripts\activate
pip install -r requirements.txt
python -m spacy download fr_core_news_sm
```

## Commandes principales

Entrainer le modele :

```bash
python main.py train
```

Predire un texte :

```bash
python main.py predict "Les cours sont bien organises"
```

Lancer l'application Streamlit :

```bash
python main.py app
```

Predire un fichier CSV depuis le script :

```bash
python src/prediction/predict.py chemin/vers/fichier.csv
```

Le CSV doit contenir une colonne `text`.

## Tests rapides

Lancer les tests unitaires legers :

```bash
python -m unittest discover -s tests
```

## Sorties attendues

- Le modele entraine est sauvegarde dans `models/best_pipeline.pkl`
- L'encodeur de labels est sauvegarde dans `models/label_encoder.pkl`

## Limites actuelles

- Une partie des labels semble provenir d'une annotation automatique, donc les metriques doivent etre interpretees avec prudence.
- Quelques scripts d'analyse ou de visualisation historiques peuvent encore exister hors du pipeline principal.
- Le projet ne dispose pour l'instant que de tests structurels legers.

## Prochaine etape recommandee

Normaliser tous les scripts de preprocessing autour d'un seul jeu de colonnes (`text`, `clean_text`, `sentiment`) puis ajouter des tests minimaux sur le pipeline.
