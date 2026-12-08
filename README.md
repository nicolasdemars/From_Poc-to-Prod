# Classification Multi-Label de Questions Stack Overflow

## Objectif
Prédire automatiquement les tags techniques d'une question Stack Overflow à partir de son titre (`title`).

## Architecture & Modèles livrés
1. **Machine Learning (`models/ml_tfidf_logreg_VOTRE_NOM.joblib`)** :
   - Prétraitement texte conservant les symboles techniques (`c#`, `c++`, `.net`).
   - Vectorisation **TF-IDF** (unigrammes et bigrammes).
   - Classifieur **One-Vs-Rest Logistic Regression** avec équilibrage des classes et optimisation du seuil de décision.
2. **Deep Learning (`models/dl_bert_finetuned_VOTRE_NOM/`)** :
   - Fine-tuning de **`bert-base-uncased`** avec tête de classification multi-label (`BCEWithLogitsLoss`).

## Exécution
1. Installer les dépendances : `pip install -r requirements.txt`
2. Placer `stackoverflow_posts.csv` dans le dossier `data/`
3. Entraîner le modèle ML : `python src/1_train_ml_VOTRE_NOM.py`
4. Entraîner le modèle BERT : `python src/2_train_bert_VOTRE_NOM.py`
5. Tester et générer le ZIP : `python src/3_predict_and_package.py`