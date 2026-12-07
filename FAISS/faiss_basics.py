import faiss
import numpy as np
import json

from sentence_transformers import SentenceTransformer

# 1. Load embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 2. Sample data
documents = [
    "Python is used for machine learning.",
    "Deep learning uses neural networks.",
    "FAISS performs efficient vector similarity search.",
    "The weather is sunny today.",
    "RAG combines retrieval with language models.",
    "Transformers are used in modern NLP."
]

# 3. Generate embeddings
embeddings = model.encode(
    documents,
    convert_to_numpy=True
)

# FAISS expects float32 vectors
embeddings = embeddings.astype("float32")

# 4. Normalize vectors
faiss.normalize_L2(embeddings)

# 5. Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

# 6. Add vectors
index.add(embeddings)

# 7. Search
query = "How does semantic search work?"

query_embedding = model.encode(
    [query],
    convert_to_numpy=True
).astype("float32")

faiss.normalize_L2(query_embedding)

scores, ids = index.search(query_embedding, k=3)

# 8. Display results
for score, idx in zip(scores[0], ids[0]):
    if idx != -1:
        print(f"Score: {score:.4f}")
        print(f"Document: {documents[idx]}")
        print()