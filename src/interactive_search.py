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
    """Retourne les textes les plus proches de la question avec score > threshold"""
    query_vec = model.encode([query])
    sim_scores = cosine_similarity(query_vec, embeddings)[0]
    indices = np.argsort(-sim_scores)[:k]
    results = [(texts[i], float(sim_scores[i])) for i in indices]
    # Filtrer les résultats peu pertinents
    results = [(text, score) for text, score in results if score >= threshold]
    return results

# --- 4. Fonction Memory-Augmented RAG ---
def generate_answer(query):
    """Retourne une réponse enrichie à partir des textes pertinents"""
    relevant_texts = search(query)
    if not relevant_texts:
        return "⚠️ Aucun résultat disponible."
    # Concaténer les textes pertinents pour créer une réponse enrichie
    context = " ".join([text for text, _ in relevant_texts])
    answer = f"Voici les informations que j'ai trouvées : {context}"
    return answer

# --- 5. Interface interactive console ---
print("=== Recherche interactive RAG (Memory-Augmented) ===")
print("💡 Tapez 'exit' pour quitter.\n")

while True:
    question = input("💬 Pose ta question : ").strip()
    if question.lower() in ['exit', 'quit']:
        print("👋 Au revoir !")
        break
    if not question:
        print("⚠️ Veuillez entrer une question.\n")
        continue

    # Générer et afficher la réponse enrichie
    answer = generate_answer(question)
    print(f"\n💡 Question : {question}")
    print(f"🔹 Réponse : {answer}")
    print("-" * 50)
