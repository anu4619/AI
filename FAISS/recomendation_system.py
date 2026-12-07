import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

products = [
    {"id": 101, "name": "Gaming laptop",
     "description": "High performance laptop with dedicated GPU"},

    {"id": 102, "name": "Office laptop",
     "description": "Laptop for office work and productivity"},

    {"id": 103, "name": "Gaming mouse",
     "description": "Wireless mouse designed for gaming"},

    {"id": 104, "name": "Gaming keyboard",
     "description": "Mechanical keyboard for gaming"},

    {"id": 105, "name": "Running shoes",
     "description": "Lightweight shoes for running"}
]

# Create product embeddings
descriptions = [
    p["description"] for p in products
]

embeddings = model.encode(
    descriptions,
    convert_to_numpy=True
).astype("float32")

faiss.normalize_L2(embeddings)

# Build index
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# Customer viewed product 101
viewed_product_id = 101

# Find its position
position = next(
    i for i, p in enumerate(products)
    if p["id"] == viewed_product_id
)

# Search for similar products
query_vector = embeddings[position:position + 1]

scores, ids = index.search(query_vector, k=4)

# Display recommendations, excluding itself
for score, idx in zip(scores[0], ids[0]):
    if idx != position and idx != -1:
        print(products[idx]["name"], score)