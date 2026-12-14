"""Interface Streamlit du classifieur de tags Stack Overflow."""

import streamlit as st

from src.model_service import get_predictor

st.set_page_config(page_title="Stack Overflow Tag Predictor", page_icon="🏷️")
st.title("🏷️ Prédicteur de tags Stack Overflow")
st.caption("Choisissez un modèle, saisissez une ou plusieurs questions, puis obtenez les tags techniques suggérés.")

model_label = st.selectbox("Modèle", ["BERT fine-tuné", "TF-IDF + Logistic Regression"])
model_name = "bert" if model_label.startswith("BERT") else "ml"
threshold = st.slider("Seuil de décision", 0.0, 1.0, 0.45, 0.05)
titles_text = st.text_area(
    "Questions (une par ligne)",
    placeholder="How to parse JSON response in Python using requests?\nEntity Framework LINQ query performance issue in C# .NET",
    height=150,
)

if st.button("Prédire", type="primary"):
    titles = [line.strip() for line in titles_text.splitlines() if line.strip()]
    if not titles:
        st.warning("Saisissez au moins une question.")
    else:
        try:
            with st.spinner("Chargement du modèle et prédiction…"):
                predictions = get_predictor().predict(titles, model_name, threshold)
            for title, tags in zip(titles, predictions):
                st.subheader(title)
                st.write(", ".join(f"`{tag}`" for tag in tags) if tags else "Aucun tag au seuil sélectionné.")
        except (FileNotFoundError, ValueError) as exc:
            st.error(str(exc))
