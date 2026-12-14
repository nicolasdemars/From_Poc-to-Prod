"""Interface Streamlit cliente de l'API FastAPI de prédiction."""

import os

import requests
import streamlit as st

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT_SECONDS = 300


def get_api_base_url() -> str:
    api_base_url = os.environ.get("API_BASE_URL")
    if not api_base_url:
        try:
            api_base_url = st.secrets["API_BASE_URL"]
        except (FileNotFoundError, KeyError):
            api_base_url = DEFAULT_API_BASE_URL

    if not isinstance(api_base_url, str) or not api_base_url.strip():
        raise ValueError("Configurez une URL valide dans le secret API_BASE_URL.")
    return api_base_url.strip().rstrip("/")


def request_api(method: str, path: str, payload: dict | None = None) -> dict:
    api_url = f"{API_BASE_URL}{path}"
    try:
        response = requests.request(
            method,
            api_url,
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Impossible de contacter l'API à {api_url} : {exc}"
        ) from exc

    if not response.ok:
        try:
            error_body = response.json()
        except ValueError:
            error_body = response.text
        detail = (
            error_body.get("detail", response.text)
            if isinstance(error_body, dict)
            else error_body
        )
        raise RuntimeError(f"Erreur API ({response.status_code}) : {detail}")

    try:
        result = response.json()
    except ValueError as exc:
        raise RuntimeError("L'API a renvoyé une réponse JSON invalide.") from exc
    if not isinstance(result, dict):
        raise RuntimeError("L'API a renvoyé une réponse inattendue.")
    return result


def show_predictions(titles: list[str], result: dict) -> None:
    predictions = result.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != len(titles):
        st.error("La réponse de l'API ne contient pas les prédictions attendues.")
        return

    st.caption(f"Modèle utilisé : {result.get('model', 'inconnu')}")
    for title, tags in zip(titles, predictions):
        st.subheader(title)
        st.write(
            ", ".join(f"`{tag}`" for tag in tags)
            if tags
            else "Aucun tag au seuil sélectionné."
        )


st.set_page_config(page_title="Stack Overflow Tag Predictor", page_icon="🏷️")
st.title("🏷️ Prédicteur de tags Stack Overflow")
st.caption("Saisissez un ou plusieurs titres pour obtenir des suggestions de tags techniques.")

try:
    API_BASE_URL = get_api_base_url()
except ValueError as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.caption(f"API : {API_BASE_URL}")
    if st.button("Vérifier la connexion à l'API"):
        try:
            health = request_api("GET", "/health")
            if health.get("status") == "ok":
                st.success("API disponible.")
            else:
                st.error(f"Réponse de santé inattendue : {health}")
        except RuntimeError as exc:
            st.error(str(exc))

model_label = st.selectbox(
    "Modèle",
    ["BERT fine-tuné", "TF-IDF + Logistic Regression"],
    index=1,
    help="TF-IDF est plus léger. BERT peut nécessiter davantage de mémoire sur Render.",
)
model_name = "bert" if model_label.startswith("BERT") else "ml"
threshold = st.slider("Seuil de décision", 0.0, 1.0, 0.45, 0.05)

single_tab, batch_tab = st.tabs(["Question unique", "Plusieurs questions"])

with single_tab:
    with st.form("single_prediction"):
        title = st.text_input(
            "Titre de la question",
            placeholder="How to parse JSON response in Python using requests?",
        )
        predict_single = st.form_submit_button("Prédire", type="primary")

    if predict_single:
        if not title.strip():
            st.warning("Saisissez un titre.")
        else:
            try:
                with st.spinner("Appel de l'API /predict…"):
                    result = request_api(
                        "POST",
                        "/predict",
                        {
                            "title": title.strip(),
                            "model": model_name,
                            "threshold": threshold,
                        },
                    )
                show_predictions([title.strip()], result)
            except RuntimeError as exc:
                st.error(str(exc))

with batch_tab:
    with st.form("batch_prediction"):
        titles_text = st.text_area(
            "Titres (un par ligne, maximum 128)",
            placeholder=(
                "How to parse JSON response in Python using requests?\n"
                "Entity Framework LINQ query performance issue in C# .NET"
            ),
            height=150,
        )
        predict_batch = st.form_submit_button("Prédire le lot", type="primary")

    if predict_batch:
        titles = [line.strip() for line in titles_text.splitlines() if line.strip()]
        if not titles:
            st.warning("Saisissez au moins un titre.")
        elif len(titles) > 128:
            st.error("L'API accepte au maximum 128 titres par lot.")
        else:
            try:
                with st.spinner("Appel de l'API /predict/batch…"):
                    result = request_api(
                        "POST",
                        "/predict/batch",
                        {
                            "titles": titles,
                            "model": model_name,
                            "threshold": threshold,
                        },
                    )
                show_predictions(titles, result)
            except RuntimeError as exc:
                st.error(str(exc))
