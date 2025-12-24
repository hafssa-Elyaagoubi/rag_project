import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# --- 1. Base de textes ---
texts = [
    "Mon nom est Hafssa Elyaagoubi.",
    "L'intelligence artificielle est un domaine de l'informatique.",
    "Le machine learning est une branche de l'IA.",
    "Le football est un sport populaire.",
    "Les voitures électriques sont l'avenir de la mobilité.",
    "Python est un langage de programmation très utilisé en data science."
]

# --- 2. Charger le modèle ---
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(texts)
embeddings = np.array(embeddings)

# --- 3. Fonction de recherche ---
def search(query, k=5, threshold=0.5):
    query_vec = model.encode([query])
    sim_scores = cosine_similarity(query_vec, embeddings)[0]
    indices = np.argsort(-sim_scores)[:k]
    results = [(texts[i], float(sim_scores[i])) for i in indices]
    results = [(text, score) for text, score in results if score >= threshold]
    return results

# --- 4. Fonction réponse enrichie ---
def generate_answer(query):
    relevant_texts = search(query)
    if not relevant_texts:
        return "⚠️ Aucun résultat disponible."
    context = " ".join([text for text, _ in relevant_texts])
    return f"Voici les informations que j'ai trouvées : {context}"

# --- 5. Interface web ---
st.set_page_config(page_title="RAG Project", page_icon="🤖")
st.title("💡 Recherche interactive RAG (Web)")

user_question = st.text_input("Pose ta question :")
if user_question:
    answer = generate_answer(user_question)
    st.markdown(f"**Question :** {user_question}")
    st.markdown(f"**Réponse :** {answer}")
