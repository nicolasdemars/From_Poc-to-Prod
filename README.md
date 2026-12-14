# Classification Multi-Label de Questions Stack Overflow

## Objectif
Prédire automatiquement les tags techniques d'une question Stack Overflow à partir de son titre (`title`).

## Architecture & modèles sauvegardés

Les poids et artefacts d'inférence sont versionnés dans `models/` :

1. **Machine Learning (`models/ml_tfidf_logreg_DEMARS.joblib`)** :
   - Prétraitement texte conservant les symboles techniques (`c#`, `c++`, `.net`).
   - Vectorisation **TF-IDF** (unigrammes et bigrammes).
   - Classifieur **One-Vs-Rest Logistic Regression** avec équilibrage des classes et optimisation du seuil de décision.
2. **Deep Learning (`models/dl_bert_finetuned_DEMARS/`)** :
   - Fine-tuning de **`bert-base-uncased`** avec tête de classification multi-label (`BCEWithLogitsLoss`).
   - Le checkpoint contient les poids (`model.safetensors`), la configuration, le tokenizer et l'encodeur de labels. Il est chargé une seule fois par processus lors de la première prédiction.

## Exécution
1. Installer les dépendances : `pip install -r requirements.txt`
2. Placer `stackoverflow_posts.csv` dans le dossier `data/`
3. Entraîner le modèle ML : `python src/1_train_ml_DEMARS.py`
4. Entraîner le modèle BERT : `python src/2_train_bert_DEMARS.py`
5. Tester et générer le ZIP : `python src/3_predict_and_package.py`

## API FastAPI

Lancer l'API locale :

```bash
uvicorn api:app --reload
```

- Documentation interactive : `http://127.0.0.1:8000/docs`
- Requête unique : `POST /predict`
- Requête en lot : `POST /predict/batch`

Exemple :

```json
{"title": "How to parse JSON with Python?", "model": "bert", "threshold": 0.45}
```

## Interface Web Streamlit

```bash
streamlit run app.py
```

L'interface accepte une question par ligne et utilise le modèle BERT ou ML, avec un seuil réglable.

## Déploiement sur Streamlit Community Cloud

L'application est compatible avec Streamlit Community Cloud. Le point d'entrée est `app.py`, les dépendances sont déclarées dans `requirements.txt` et les modèles sont versionnés avec Git LFS, pris en charge par Community Cloud.

1. Connectez GitHub à [Streamlit Community Cloud](https://share.streamlit.io/).
2. Cliquez sur **Create app**, puis **Yup, I have an app**.
3. Sélectionnez le dépôt `nicolasdemars/From_Poc-to-Prod`, la branche `main` et le fichier `app.py`.
4. Cliquez sur **Deploy**. Aucun secret ni fichier de configuration supplémentaire n'est requis.

Les nouveaux commits poussés sur `main` seront ensuite déployés automatiquement. Si le modèle BERT dépasse les ressources disponibles ou entraîne un redémarrage, choisissez **TF-IDF + Logistic Regression** dans l'application, qui est beaucoup plus léger.

## Déploiement Hugging Face Spaces

Le `Dockerfile` expose Streamlit sur le port `7860`, attendu par un Space Docker.

```bash
docker build -t stackoverflow-tag-predictor .
docker run --rm -p 7860:7860 stackoverflow-tag-predictor
```

Pour déployer, créez un Space de type **Docker**, poussez ce dépôt sur GitHub puis reliez-le au Space (ou poussez le même contenu vers le dépôt du Space).

## Déploiement sur Render

Le fichier `render.yaml` configure un service web Docker pour l'interface Streamlit.

1. Poussez les changements sur la branche GitHub à déployer.
2. Dans Render, choisissez **New + > Blueprint** et connectez ce dépôt.
3. Vérifiez le service `stackoverflow-tag-predictor`, puis choisissez **Apply**.
4. Render construit l'image et fournit l'URL publique du service.

Le service utilise le port fourni par Render et conserve le port `7860` par défaut pour Hugging Face Spaces. Le modèle BERT pèse environ 438 Mo ; sur l'offre gratuite, privilégiez le modèle **TF-IDF + Logistic Regression** dans l'interface, car BERT peut dépasser la mémoire disponible. Une offre avec davantage de mémoire peut être nécessaire pour BERT.
