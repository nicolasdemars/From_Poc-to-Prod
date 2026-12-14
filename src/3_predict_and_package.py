import os
import zipfile
import joblib
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

YOUR_NAME = "DEMARS"  # <-- Remplacez par votre nom
ML_PATH = f"models/ml_tfidf_logreg_{YOUR_NAME}.joblib"
DL_DIR = f"models/dl_bert_finetuned_{YOUR_NAME}"
ZIP_FILENAME = f"projet_stackoverflow_{YOUR_NAME}.zip"

def predict_ml(titles):
    bundle = joblib.load(ML_PATH)
    vec = bundle["vectorizer"]
    clf = bundle["classifier"]
    mlb = bundle["mlb"]
    thresh = bundle["threshold"]

    X_vec = vec.transform([t.lower() for t in titles])
    probs = clf.predict_proba(X_vec)
    preds = (probs >= thresh).astype(int)
    return mlb.inverse_transform(preds)

def predict_dl(titles, threshold=0.45):
    tokenizer = AutoTokenizer.from_pretrained(DL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(DL_DIR)
    mlb = joblib.load(os.path.join(DL_DIR, f"mlb_{YOUR_NAME}.joblib"))
    model.eval()

    inputs = tokenizer(titles, padding=True, truncation=True, max_length=64, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.sigmoid(logits).numpy()
    preds = (probs >= threshold).astype(int)
    return mlb.inverse_transform(preds)

def create_project_zip():
    with zipfile.ZipFile(ZIP_FILENAME, "w", zipfile.ZIP_DEFLATED) as zipf:
        for folder in ["src", "models", "data"]:
            if not os.path.exists(folder):
                continue
            for root, _, files in os.walk(folder):
                for file in files:
                    filepath = os.path.join(root, file)
                    zipf.write(filepath)
        # Inclure les éléments nécessaires à l'API, l'interface et au déploiement.
        for root_file in ["requirements.txt", "README.md", "api.py", "app.py", "Dockerfile", ".dockerignore"]:
            if os.path.exists(root_file):
                zipf.write(root_file)
    print(f"\nArchive ZIP générée avec succès : {ZIP_FILENAME}")

if __name__ == "__main__":
    sample_titles = [
        "How to parse JSON response in Python using requests?",
        "Entity Framework LINQ query performance issue in C# .NET",
        "jQuery AJAX POST request not working with PHP session"
    ]

    print("--- Test Modèle Machine Learning (TF-IDF + LogReg) ---")
    for title, tags in zip(sample_titles, predict_ml(sample_titles)):
        print(f"Titre : {title}\n  -> Tags prédits : {tags}")

    print("\n--- Test Modèle Deep Learning (BERT Fine-Tuné) ---")
    for title, tags in zip(sample_titles, predict_dl(sample_titles)):
        print(f"Titre : {title}\n  -> Tags prédits : {tags}")

    create_project_zip()
