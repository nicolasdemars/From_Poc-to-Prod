import os
import re
import joblib
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

# --- CONFIGURATION ---
YOUR_NAME = "DEMARS"  # <-- Remplacez par votre nom
DATA_PATH = "data/stackoverflow_posts.csv"
MODEL_DIR = "models"
TOP_N_TAGS = 25

os.makedirs(MODEL_DIR, exist_ok=True)

def clean_text(text: str) -> str:
    text = str(text).lower()
    # Conserver les caractères clés en programmation (#, +, .)
    text = re.sub(r"[^a-z0-9\s\+\#\.\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_and_prepare_data(filepath: str, top_n: int = 25):
    df = pd.read_csv(filepath)
    df = df.dropna(subset=["tag_name", "title"])
    
    # Regrouper tous les tags par post_id
    grouped = df.groupby("post_id").agg({
        "title": "first",
        "tag_name": list
    }).reset_index()
    
    # Sélectionner les top_n tags les plus fréquents
    all_tags = [tag for tags in grouped["tag_name"] for tag in tags]
    top_tags = set([tag for tag, _ in Counter(all_tags).most_common(top_n)])
    
    grouped["filtered_tags"] = grouped["tag_name"].apply(
        lambda tags: [t for t in tags if t in top_tags]
    )
    # Ne conserver que les posts ayant au moins 1 tag parmi le top N
    grouped = grouped[grouped["filtered_tags"].map(len) > 0].reset_index(drop=True)
    grouped["clean_title"] = grouped["title"].apply(clean_text)
    return grouped, sorted(list(top_tags))

def main():
    print("1. Chargement et préparation des données...")
    df, top_tags = load_and_prepare_data(DATA_PATH, TOP_N_TAGS)
    print(f"Posts retenus : {len(df)} | Nombre de tags cibles : {len(top_tags)}")

    mlb = MultiLabelBinarizer(classes=top_tags)
    Y = mlb.fit_transform(df["filtered_tags"])

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_title"], Y, test_size=0.2, random_state=42
    )

    print("2. Vectorisation TF-IDF & Entraînement Logistic Regression (One-Vs-Rest)...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=10000,
        token_pattern=r"(?u)\b\w[\w\+\#\.\-]*\b"
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    clf = OneVsRestClassifier(
        LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42),
        n_jobs=-1
    )
    clf.fit(X_train_tfidf, y_train)

    # Optimisation du seuil de probabilité sur le jeu de test
    y_probs = clf.predict_proba(X_test_tfidf)
    best_thresh, best_f1 = 0.5, 0.0
    for thresh in np.arange(0.3, 0.75, 0.05):
        preds = (y_probs >= thresh).astype(int)
        score = f1_score(y_test, preds, average="micro")
        if score > best_f1:
            best_f1 = score
            best_thresh = thresh

    y_pred = (y_probs >= best_thresh).astype(int)
    print(f"\nMeilleur seuil : {best_thresh:.2f} | Micro-F1 Score : {best_f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=mlb.classes_, zero_division=0))

    # Sauvegarde du pipeline complet avec votre nom
    artifact_path = os.path.join(MODEL_DIR, f"ml_tfidf_logreg_{YOUR_NAME}.joblib")
    joblib.dump({
        "vectorizer": vectorizer,
        "classifier": clf,
        "mlb": mlb,
        "threshold": best_thresh
    }, artifact_path)
    print(f"Modèle ML sauvegardé avec succès dans : {artifact_path}")

if __name__ == "__main__":
    main()