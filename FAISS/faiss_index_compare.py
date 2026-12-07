
import faiss
import numpy as np
import time
import os

# ==========================================
# CONFIGURATION
# ==========================================

DIMENSION = 384
NUM_VECTORS = 20000
NUM_QUERIES = 200
TOP_K = 10

NLIST = 100
NPROBE = 10

HNSW_M = 32
EF_CONSTRUCTION = 80
EF_SEARCH = 64

PQ_M = 48
PQ_NBITS = 8

OUTPUT_DIR = "faiss_indexes"
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(42)


# ==========================================
# 1. GENERATE SAMPLE DATA
# ==========================================

print("Generating vectors...")

vectors = np.random.randn(
    NUM_VECTORS, DIMENSION
).astype("float32")

# Normalize vectors for cosine similarity
faiss.normalize_L2(vectors)

# Generate queries near randomly selected
# existing vectors to make retrieval meaningful
query_positions = np.random.choice(
    NUM_VECTORS,
    NUM_QUERIES,
    replace=False
)

queries = vectors[query_positions].copy()

queries += (
    0.05 * np.random.randn(
        NUM_QUERIES, DIMENSION
    ).astype("float32")
)

faiss.normalize_L2(queries)

vectors = np.ascontiguousarray(vectors)
queries = np.ascontiguousarray(queries)


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def calculate_recall(exact_ids, approximate_ids):

    total_recall = 0

    for exact, approximate in zip(
        exact_ids, approximate_ids
    ):

        exact_set = set(exact)
        approximate_set = set(approximate)

        recall = (
            len(exact_set & approximate_set)
            / len(exact_set)
        )

        total_recall += recall

    return total_recall / len(exact_ids)


def benchmark_search(index, queries, top_k):

    # Warm-up
    index.search(queries[:5], top_k)

    # Repeat search for a more stable measurement
    repetitions = 5

    start = time.perf_counter()

    for _ in range(repetitions):
        scores, ids = index.search(
            queries, top_k
        )

    elapsed = time.perf_counter() - start

    total_queries = len(queries) * repetitions

    average_latency_ms = (
        elapsed / total_queries
    ) * 1000

    return scores, ids, average_latency_ms


def save_index(index, filename):

    path = os.path.join(OUTPUT_DIR, filename)

    faiss.write_index(index, path)

    size_mb = os.path.getsize(path) / (
        1024 * 1024
    )

    return size_mb


# ==========================================
# 3. EXACT BASELINE: INDEXFLATIP
# ==========================================

print("\nBuilding IndexFlatIP...")

flat_index = faiss.IndexFlatIP(DIMENSION)

start = time.perf_counter()

flat_index.add(vectors)

flat_build_time = time.perf_counter() - start

flat_scores, flat_ids, flat_latency = (
    benchmark_search(
        flat_index, queries, TOP_K
    )
)

flat_size = save_index(
    flat_index, "flat.index"
)

results = []

results.append({
    "name": "IndexFlatIP",
    "train_time": 0,
    "build_time": flat_build_time,
    "latency": flat_latency,
    "recall": 1.0,
    "size": flat_size
})


# ==========================================
# 4. HNSW: GRAPH-BASED SEARCH
# ==========================================

print("\nBuilding IndexHNSWFlat...")

hnsw_index = faiss.IndexHNSWFlat(
    DIMENSION,
    HNSW_M,
    faiss.METRIC_INNER_PRODUCT
)

hnsw_index.hnsw.efConstruction = EF_CONSTRUCTION
hnsw_index.hnsw.efSearch = EF_SEARCH

start = time.perf_counter()

hnsw_index.add(vectors)

hnsw_build_time = time.perf_counter() - start

hnsw_scores, hnsw_ids, hnsw_latency = (
    benchmark_search(
        hnsw_index, queries, TOP_K
    )
)

hnsw_recall = calculate_recall(
    flat_ids, hnsw_ids
)

hnsw_size = save_index(
    hnsw_index, "hnsw.index"
)

results.append({
    "name": "IndexHNSWFlat",
    "train_time": 0,
    "build_time": hnsw_build_time,
    "latency": hnsw_latency,
    "recall": hnsw_recall,
    "size": hnsw_size
})


# ==========================================
# 5. IVF: CLUSTER-BASED SEARCH
# ==========================================

print("\nBuilding IndexIVFFlat...")

quantizer = faiss.IndexFlatIP(DIMENSION)

ivf_index = faiss.IndexIVFFlat(
    quantizer,
    DIMENSION,
    NLIST,
    faiss.METRIC_INNER_PRODUCT
)

# Train IVF centroids
start = time.perf_counter()

ivf_index.train(vectors)

ivf_train_time = time.perf_counter() - start

# Add vectors
start = time.perf_counter()

ivf_index.add(vectors)

ivf_build_time = time.perf_counter() - start

# Search selected clusters
ivf_index.nprobe = NPROBE

ivf_scores, ivf_ids, ivf_latency = (
    benchmark_search(
        ivf_index, queries, TOP_K
    )
)

ivf_recall = calculate_recall(
    flat_ids, ivf_ids
)

ivf_size = save_index(
    ivf_index, "ivf.index"
)

results.append({
    "name": "IndexIVFFlat",
    "train_time": ivf_train_time,
    "build_time": ivf_build_time,
    "latency": ivf_latency,
    "recall": ivf_recall,
    "size": ivf_size
})


# ==========================================
# 6. IVFPQ: CLUSTERING + COMPRESSION
# ==========================================

print("\nBuilding IndexIVFPQ...")

quantizer_pq = faiss.IndexFlatIP(DIMENSION)

pq_index = faiss.IndexIVFPQ(
    quantizer_pq,
    DIMENSION,
    NLIST,
    PQ_M,
    PQ_NBITS,
    faiss.METRIC_INNER_PRODUCT
)

# Train IVF and PQ components
start = time.perf_counter()

pq_index.train(vectors)

pq_train_time = time.perf_counter() - start

# Add compressed vectors
start = time.perf_counter()

pq_index.add(vectors)

pq_build_time = time.perf_counter() - start

pq_index.nprobe = NPROBE

pq_scores, pq_ids, pq_latency = (
    benchmark_search(
        pq_index, queries, TOP_K
    )
)

pq_recall = calculate_recall(
    flat_ids, pq_ids
)

pq_size = save_index(
    pq_index, "ivfpq.index"
)

results.append({
    "name": "IndexIVFPQ",
    "train_time": pq_train_time,
    "build_time": pq_build_time,
    "latency": pq_latency,
    "recall": pq_recall,
    "size": pq_size
})


# ==========================================
# 7. DISPLAY COMPARISON
# ==========================================

print("\n" + "=" * 90)

print("FAISS INDEX COMPARISON")

print("=" * 90)

print(
    f"{'Index':<18}"
    f"{'Train(s)':>11}"
    f"{'Add(s)':>11}"
    f"{'Query(ms)':>13}"
    f"{'Recall@10':>13}"
    f"{'Size(MB)':>12}"
)

print("-" * 90)

for result in results:

    print(
        f"{result['name']:<18}"
        f"{result['train_time']:>11.4f}"
        f"{result['build_time']:>11.4f}"
        f"{result['latency']:>13.4f}"
        f"{result['recall']:>13.4f}"
        f"{result['size']:>12.2f}"
    )

print("=" * 90)

print("\nIndex files saved inside:", OUTPUT_DIR)
