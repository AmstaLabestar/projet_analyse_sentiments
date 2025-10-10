import pandas as pd

# Charger ton fichier existant
df = pd.read_csv("./csv.csv", sep="\t")  # ou ',' si CSV classique

# Garder uniquement les colonnes utiles
df_ml = df[['post_id', 'clean_text', 'sentiment']].copy()

# Transformer les labels en numérique si besoin
label_map = {'positif': 1, 'négatif': 0, 'mixte': 2}
df_ml['label'] = df_ml['sentiment'].map(label_map)

# Sauvegarder le CSV final prêt à l'emploi
df_ml.to_csv("avis_users_clean.csv", index=False)
print("CSV prêt !")
