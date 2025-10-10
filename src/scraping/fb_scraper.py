# =======================
#  Script : fb_scraper.py
#  Objectif : Collecter automatiquement les publications Facebook de l’UVBF
#  Outil : Selenium + BeautifulSoup
#  Auteur : Bikienga Hamza & Kassongo Moussa, Maranga Nematou
# =======================

import os
import time
import csv
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
from bs4 import BeautifulSoup

# --- Paramètres de connexion Facebook ---
FB_EMAIL = os.getenv("FB_EMAIL")     # Identifiant Facebook (stocké dans les variables d’environnement)
FB_PASS = os.getenv("FB_PASS")       # Mot de passe Facebook (jamais en clair dans le code)

# URL cible : page officielle de l’Université Virtuelle du Burkina Faso
TARGET_URL = "https://web.facebook.com/uvburkina"

# Nom du fichier de sortie CSV contenant les publications extraites
OUTPUT = "fb_selenium_posts.csv"

# =====================================================
# 1️⃣ Initialisation du navigateur automatisé Chrome
# =====================================================
def init_driver(headless=True):
    """Initialise le driver Chrome avec des options adaptées au scraping."""
    chrome_options = Options()
    
    # Option : mode invisible (headless) pour exécuter sans interface graphique
    if headless:
        chrome_options.add_argument("--headless=new")
    
    # Options nécessaires pour éviter certains crashs dans les environnements limités
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    chrome_options.add_argument("--disable-gpu")
    
    # Langue configurée en français
    chrome_options.add_argument("--lang=fr-FR")
    
    # Téléchargement automatique du bon driver Chrome
    driver = webdriver.Chrome(ChromeDriverManager().install(), options=chrome_options)
    
    # Taille de fenêtre standard (pour éviter que Facebook cache certains éléments)
    driver.set_window_size(1200, 900)
    
    return driver


# =====================================================
# 2️⃣ Connexion automatique à Facebook
# =====================================================
def fb_login(driver, email, password):
    """Ouvre la page Facebook, saisit les identifiants et se connecte."""
    driver.get("https://web.facebook.com/login")
    time.sleep(2)  # Attente pour le chargement de la page
    
    # Récupération des champs de saisie par leur ID HTML
    email_input = driver.find_element(By.ID, "email")
    pass_input = driver.find_element(By.ID, "pass")
    
    # Saisie des identifiants et envoi
    email_input.send_keys(email)
    pass_input.send_keys(password)
    pass_input.send_keys(Keys.ENTER)
    
    # Pause le temps que Facebook charge la page d’accueil
    time.sleep(5)


# =====================================================
# 3️⃣ Défilement automatique et extraction du contenu
# =====================================================
def scroll_and_collect(driver, url, scrolls=6, pause=2):
    """
    Fait défiler la page cible plusieurs fois pour charger les publications,
    puis extrait les textes et liens avec BeautifulSoup.
    """
    driver.get(url)
    time.sleep(4)  # Laisse le temps au contenu initial de s’afficher
    
    body = driver.find_element(By.TAG_NAME, "body")
    
    # Défilement progressif pour charger les posts dynamiques
    for i in range(scrolls):
        body.send_keys(Keys.END)  # Scroll jusqu’en bas
        time.sleep(pause)         # Petite pause pour charger les nouvelles publications
    
    # Récupération du contenu HTML complet après le défilement
    html = driver.page_source
    soup = BeautifulSoup(html, "html.parser")
    posts = []
    
    # Chaque publication est dans un div contenant l’attribut "data-pagelet"
    article_tags = soup.find_all("div", attrs={"data-pagelet": True})
    
    for a in article_tags:
        # Extraction du texte dans les balises principales
        text_elems = a.find_all(["p", "span", "div"])
        text = " ".join([t.get_text(separator=" ", strip=True) for t in text_elems])
        
        # Ignore les textes trop courts ou non pertinents
        if len(text) < 20:
            continue
        
        # Extraction du lien éventuel attaché à la publication
        link = None
        a_tag = a.find("a", href=True)
        if a_tag:
            link = a_tag["href"]
        
        # Ajout du résultat dans la liste des publications
        posts.append({"text": text, "link": link})
    
    return posts


# =====================================================
# 4️⃣ Sauvegarde des publications dans un fichier CSV
# =====================================================
def save_csv(posts, filename=OUTPUT):
    """Sauvegarde les publications extraites dans un fichier CSV structuré."""
    keys = ["text", "link"]
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()  # Écrit les noms de colonnes
        for p in posts:
            writer.writerow(p)  # Écrit chaque ligne


# =====================================================
# 5️⃣ Exécution principale du script
# =====================================================
if __name__ == "__main__":
    # Vérification des identifiants
    if not FB_EMAIL or not FB_PASS:
        raise SystemExit("⚠️  Erreur : veuillez définir FB_EMAIL et FB_PASS comme variables d’environnement.")
    
    # Initialisation du navigateur (headless=False pour voir le processus en action)
    driver = init_driver(headless=False)
    
    try:
        # Connexion à Facebook
        fb_login(driver, FB_EMAIL, FB_PASS)
        
        # Extraction des publications UVBF
        posts = scroll_and_collect(driver, TARGET_URL, scrolls=8, pause=2)
        print(f"✅ Extraction terminée : environ {len(posts)} publications trouvées.")
        
        # Sauvegarde des données
        save_csv(posts)
        print(f"📁 Données sauvegardées dans : {OUTPUT}")
    
    finally:
        # Fermeture propre du navigateur
        driver.quit()
        print("🚪 Navigateur fermé proprement.")
                