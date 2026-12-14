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

Lancer l'API dans un terminal :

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

L'interface appelle l'API FastAPI (`/health`, `/predict` et `/predict/batch`). En local, elle utilise par défaut `http://127.0.0.1:8000`.

Lancer l'interface dans un deuxième terminal, en laissant l'API démarrée dans le premier :

```bash
streamlit run app.py
```

L'interface permet de vérifier la connexion à l'API, de prédire les tags d'une question ou d'un lot de 128 questions maximum, et de choisir le modèle et son seuil.

## Déploiement sur Streamlit Community Cloud

L'interface Streamlit est déployée sur Community Cloud et l'API FastAPI sur Render. Le point d'entrée Streamlit est `app.py`, les dépendances sont déclarées dans `requirements.txt` et les modèles sont versionnés avec Git LFS, pris en charge par Community Cloud.

1. Connectez GitHub à [Streamlit Community Cloud](https://share.streamlit.io/).
2. Cliquez sur **Create app**, puis **Yup, I have an app**.
3. Sélectionnez le dépôt `nicolasdemars/From_Poc-to-Prod`, la branche `main` et le fichier `app.py`.
4. Cliquez sur **Deploy**.
5. Après avoir déployé l'API sur Render, ouvrez les paramètres de l'application Streamlit et ajoutez ce secret, en remplaçant l'URL par celle du service API Render :

   ```toml
   API_BASE_URL = "https://<url-du-service-api>.onrender.com"
   ```

Les nouveaux commits poussés sur `main` seront ensuite déployés automatiquement. Si le modèle BERT dépasse les ressources disponibles sur Render, choisissez **TF-IDF + Logistic Regression**, qui est beaucoup plus léger.

## Déploiement Hugging Face Spaces

Le `Dockerfile` expose Streamlit sur le port `7860`, attendu par un Space Docker.

```bash
docker build -t stackoverflow-tag-predictor .
docker run --rm -p 7860:7860 stackoverflow-tag-predictor
```

Pour déployer, créez un Space de type **Docker**, poussez ce dépôt sur GitHub puis reliez-le au Space (ou poussez le même contenu vers le dépôt du Space).

## Déploiement sur Render

Le fichier `render.yaml` configure le service web FastAPI. Le `Dockerfile.api` démarre Uvicorn sur le port fourni par Render et expose le contrôle de santé `/health`.

Pour le Blueprint Render déjà créé, synchronisez les changements du dépôt et attendez la fin du déploiement. L'URL du service Render est l'URL de base à configurer comme secret `API_BASE_URL` dans Streamlit Community Cloud.

Le `Dockerfile` principal reste destiné à l'interface Streamlit sur Hugging Face Spaces, avec le port `7860` par défaut. Le modèle BERT pèse environ 438 Mo ; sur l'offre gratuite Render, privilégiez **TF-IDF + Logistic Regression**, car BERT peut dépasser la mémoire disponible. Une offre avec davantage de mémoire peut être nécessaire pour BERT.
