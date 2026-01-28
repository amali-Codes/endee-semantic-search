import os
import numpy as np
from sentence_transformers import SentenceTransformer

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load documents
documents = {}
data_path = "data/documents"

for filename in os.listdir(data_path):
    with open(os.path.join(data_path, filename), "r", encoding="utf-8") as f:
        documents[filename] = f.read()

# Create embeddings (mocking retrieval from Endee)
doc_texts = list(documents.values())
doc_names = list(documents.keys())
doc_embeddings = model.encode(doc_texts)

def cosine_similarity(a, b):
    # normalize vectors
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return np.dot(a, b)


# Query
query = input("Enter your search query: ")
query_embedding = model.encode([query])[0]

# Compute similarity
scores = []
for name, emb in zip(doc_names, doc_embeddings):
    score = cosine_similarity(query_embedding, emb)
    scores.append((name, score))

# Sort results
scores.sort(key=lambda x: x[1], reverse=True)

print("\nTop matching documents:")
for name, score in scores[:3]:
    print(f"{name} (score: {score:.2f})")
    print(documents[name])
    print("-"*50)


