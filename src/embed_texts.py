from sentence_transformers import SentenceTransformer

texts = [
    "L'intelligence artificielle est un domaine de l'informatique.",
    "Le machine learning est une branche de l'IA.",
    "Le football est un sport populaire."
]

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(texts)

print("Nombre de textes :", len(embeddings))
print("Dimension du vecteur :", embeddings[0].shape)
