import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Texte à encoder
texts = [
    "L'intelligence artificielle est un domaine de l'informatique.",
    "Le machine learning est une branche de l'IA.",
    "Le football est un sport populaire."
]

# Charger le modèle
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(texts)

# Convertir en float32 (obligatoire pour FAISS)
embeddings = np.array(embeddings).astype('float32')

# Créer l'index FAISS
dimension = embeddings.shape[1]  # 384
index = faiss.IndexFlatL2(dimension)  # L2 = distance euclidienne
index.add(embeddings)

print(f"Index créé avec {index.ntotal} vecteurs")
