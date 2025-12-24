import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# --- 1. Texte de la base ---
texts = [
    "L'intelligence artificielle est un domaine de l'informatique.",
    "Le machine learning est une branche de l'IA.",
    "Le football est un sport populaire."
]

# --- 2. Charger le modèle ---
model = SentenceTransformer("all-MiniLM-L6-v2")

# --- 3. Encoder les textes ---
embeddings = model.encode(texts)
embeddings = np.array(embeddings).astype('float32')

# --- 4. Créer l'index FAISS ---
dimension = embeddings.shape[1]  # 384
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# --- 5. Fonction de recherche ---
def search(query, k=1):
    query_vec = model.encode([query])
    query_vec = np.array(query_vec).astype('float32')
    distances, indices = index.search(query_vec, k)
    results = [(texts[i], float(distances[0][j])) for j, i in enumerate(indices[0])]
    return results

# --- 6. Exemple de recherche ---
question = "Qu'est-ce que le machine learning ?"
results = search(question, k=2)

print(f"Question : {question}\n")
for text, distance in results:
    print(f"Texte proche : {text} (distance : {distance:.4f})")
