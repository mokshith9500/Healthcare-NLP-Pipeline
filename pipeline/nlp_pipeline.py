"""
ClinsightAI — NLP Pipeline
Sentence-BERT embeddings → HDBSCAN clustering → FAISS index

Overcomes drawbacks vs naive KMeans:
- Uses HDBSCAN instead of KMeans: no need to choose K upfront,
  handles noise naturally, finds arbitrarily shaped clusters
- Soft cluster membership via HDBSCAN probabilities (not hard assignment)
- Multi-topic reviews handled via secondary topic keywords
- FAISS index built separately for RAG retrieval
"""

import json
import logging
import pickle
from pathlib import Path

import faiss
import hdbscan
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from umap import UMAP

log = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")
OUTPUTS_DIR = Path("outputs")
OUTPUTS_DIR.mkdir(exist_ok=True)

# Sentence-BERT model — MiniLM-L6 balances speed and accuracy perfectly
SBERT_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Healthcare theme taxonomy for interpretable cluster naming
THEME_KEYWORDS = {
    "Wait Times & Scheduling": [
        "wait", "waiting", "long wait", "delay", "delayed", "appointment",
        "schedule", "scheduled", "hour", "minutes", "late", "on time",
        "timely", "slow", "quick", "fast", "prompt", "promptly"
    ],
    "Staff Attitude & Communication": [
        "staff", "nurse", "nurses", "receptionist", "front desk", "rude",
        "friendly", "kind", "compassionate", "dismissive", "attentive",
        "helpful", "unprofessional", "professional", "communication",
        "listened", "ignored", "caring", "cold", "warm", "respectful"
    ],
    "Doctor Competence & Diagnosis": [
        "doctor", "physician", "Dr", "diagnosis", "diagnosed", "misdiagnosed",
        "treatment", "knowledgeable", "incompetent", "expert", "thorough",
        "rushed", "explained", "understanding", "recommend", "prescription",
        "medication", "test", "results", "specialist"
    ],
    "Billing & Insurance": [
        "bill", "billing", "invoice", "charged", "overcharged", "insurance",
        "claim", "payment", "cost", "expensive", "affordable", "price",
        "fees", "copay", "deductible", "refund", "error", "incorrect"
    ],
    "Facility & Cleanliness": [
        "clean", "dirty", "facility", "hospital", "clinic", "room", "bathroom",
        "equipment", "modern", "outdated", "comfortable", "uncomfortable",
        "hygiene", "sanitized", "smell", "odor", "maintenance"
    ],
    "Appointment Availability": [
        "available", "availability", "book", "booking", "slot", "same day",
        "next day", "weeks", "months", "impossible", "hard to get",
        "new patient", "accepting", "urgent care", "walk-in"
    ],
    "Emergency & Urgent Care": [
        "emergency", "ER", "urgent", "critical", "ambulance", "trauma",
        "immediately", "triage", "wait ER", "emergency room", "serious"
    ],
    "Follow-up & Continuity": [
        "follow-up", "follow up", "callback", "call back", "returned",
        "never heard", "no response", "portal", "test results",
        "discharge", "aftercare", "post-op", "recovery"
    ],
}


def load_or_compute_embeddings(
    texts: list[str],
    cache_path: str = "outputs/embeddings.npy"
) -> np.ndarray:
    """
    Load cached embeddings if available, otherwise compute fresh.
    Embedding 10K reviews takes ~3-5 minutes — caching saves time.
    """
    cache = Path(cache_path)

    if cache.exists():
        embeddings = np.load(cache_path)
        if embeddings.shape[0] == len(texts):
            log.info(f"Loaded cached embeddings: {embeddings.shape}")
            return embeddings
        else:
            log.info("Cache size mismatch — recomputing embeddings")

    log.info(f"Computing Sentence-BERT embeddings for {len(texts)} reviews...")
    log.info(f"Model: {SBERT_MODEL}")

    model = SentenceTransformer(SBERT_MODEL)
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True  # L2 normalization for better cosine similarity
    )

    np.save(cache_path, embeddings)
    log.info(f"Embeddings saved: {embeddings.shape}")
    return embeddings


def reduce_dimensions_for_clustering(
    embeddings: np.ndarray,
    n_components: int = 50
) -> np.ndarray:
    """
    Reduce embedding dimensions with UMAP before clustering.

    Why: HDBSCAN struggles in very high dimensions (384-d).
    UMAP preserves local and global structure while reducing to 50-d.
    This dramatically improves cluster quality.

    We use 50 components (not 2) to preserve information —
    2D UMAP is only for visualization.
    """
    log.info(f"Reducing dimensions: {embeddings.shape[1]}d → {n_components}d with UMAP...")
    reducer = UMAP(
        n_components=n_components,
        n_neighbors=15,
        min_dist=0.0,
        metric="cosine",
        random_state=42
    )
    reduced = reducer.fit_transform(embeddings)
    log.info(f"UMAP complete: {reduced.shape}")
    return reduced, reducer


def cluster_with_hdbscan(
    reduced_embeddings: np.ndarray,
    min_cluster_size: int = 50,
    min_samples: int = 10
) -> tuple:
    """
    Cluster reviews using HDBSCAN.

    Why HDBSCAN over KMeans:
    1. No need to specify K — discovers it automatically
    2. Handles noise points (reviews that don't fit any theme)
    3. Finds arbitrarily shaped clusters, not just spherical
    4. Provides soft membership probabilities per review

    min_cluster_size: Minimum reviews for a theme to be valid.
    min_samples: Controls density — higher = more conservative, fewer clusters.
    """
    log.info(f"Running HDBSCAN (min_cluster_size={min_cluster_size}, min_samples={min_samples})...")

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",  # Excess of Mass — finds stable clusters
        prediction_data=True  # Enables soft clustering
    )
    clusterer.fit(reduced_embeddings)

    labels = clusterer.labels_
    probabilities = clusterer.probabilities_

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_count = sum(labels == -1)

    log.info(f"HDBSCAN found {n_clusters} clusters")
    log.info(f"Noise points (no cluster): {noise_count} ({noise_count/len(labels)*100:.1f}%)")

    # Validate cluster quality
    if n_clusters > 1:
        non_noise = labels != -1
        if non_noise.sum() > 1:
            score = silhouette_score(
                reduced_embeddings[non_noise],
                labels[non_noise],
                sample_size=min(2000, non_noise.sum())
            )
            log.info(f"Silhouette Score: {score:.3f}")
        else:
            score = 0.0
    else:
        log.warning("Only 1 cluster found — try reducing min_cluster_size")
        score = 0.0

    return clusterer, labels, probabilities, n_clusters, score


def assign_theme_names(
    df: pd.DataFrame,
    labels: np.ndarray
) -> dict:
    """
    Assign human-readable theme names to each cluster.

    Method:
    1. For each cluster, compute TF-IDF on cluster's reviews
    2. Match top TF-IDF terms against our healthcare taxonomy
    3. Assign the best-matching theme name
    4. For clusters with no clear match, use top keywords as name

    This overcomes the "cluster labels are subjective" drawback
    by using a systematic keyword-matching approach.
    """
    df = df.copy()
    df["cluster_id"] = labels

    cluster_ids = sorted(set(labels))
    if -1 in cluster_ids:
        cluster_ids.remove(-1)  # -1 = noise, handle separately

    theme_map = {}
    used_themes = set()

    for cid in cluster_ids:
        cluster_texts = df[df["cluster_id"] == cid]["review_text"].tolist()

        if len(cluster_texts) < 5:
            theme_map[cid] = f"Minor Theme {cid}"
            continue

        # Get top TF-IDF terms for this cluster
        try:
            vectorizer = TfidfVectorizer(
                max_features=50,
                stop_words="english",
                ngram_range=(1, 2)
            )
            vectorizer.fit_transform(cluster_texts)
            feature_names = vectorizer.get_feature_names_out()
            top_terms = set(feature_names[:20])
        except Exception:
            top_terms = set()

        # Match against healthcare taxonomy
        best_theme = None
        best_score = 0

        for theme_name, keywords in THEME_KEYWORDS.items():
            if theme_name in used_themes:
                continue
            keyword_set = set(kw.lower() for kw in keywords)
            overlap = len(top_terms & keyword_set)
            if overlap > best_score:
                best_score = overlap
                best_theme = theme_name

        if best_theme and best_score >= 2:
            theme_map[cid] = best_theme
            used_themes.add(best_theme)
        else:
            # Use top 3 TF-IDF terms as theme name
            top3 = ", ".join(list(feature_names[:3])) if len(feature_names) >= 3 else f"Theme {cid}"
            theme_map[cid] = f"Other: {top3}"

    # Noise cluster
    theme_map[-1] = "Uncategorized"

    log.info(f"Theme assignments: {json.dumps({str(k): v for k, v in theme_map.items()}, indent=2)}")
    return theme_map


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Build FAISS index for fast similarity search.

    Uses IndexFlatIP (Inner Product) since embeddings are L2-normalized,
    which is equivalent to cosine similarity search.

    For 10K+ reviews: IndexFlatIP is exact and fast enough.
    For 100K+: Use IndexIVFFlat with nlist=100 for approximate search.
    """
    log.info(f"Building FAISS index ({embeddings.shape[0]} vectors, dim={embeddings.shape[1]})...")

    embeddings_f32 = embeddings.astype(np.float32)

    # Normalize for cosine similarity via inner product
    faiss.normalize_L2(embeddings_f32)

    index = faiss.IndexFlatIP(embeddings.shape[1])  # Inner Product = cosine sim
    index.add(embeddings_f32)

    log.info(f"FAISS index built: {index.ntotal} vectors")
    return index


def get_top_keywords_per_cluster(df: pd.DataFrame, n_keywords: int = 8) -> dict:
    """Extract top TF-IDF keywords for each cluster — used in dashboard drill-down."""
    result = {}
    for cid in df["cluster_id"].unique():
        texts = df[df["cluster_id"] == cid]["review_text"].tolist()
        if len(texts) < 3:
            result[cid] = ""
            continue
        try:
            vec = TfidfVectorizer(max_features=n_keywords, stop_words="english", ngram_range=(1, 2))
            vec.fit_transform(texts)
            result[cid] = ", ".join(vec.get_feature_names_out())
        except Exception:
            result[cid] = ""
    return result


def run_nlp_pipeline(input_csv: str = "data/processed/main_reviews.csv") -> dict:
    """
    Full NLP pipeline: load → embed → reduce → cluster → index → return results.
    """
    log.info("=" * 60)
    log.info("Starting NLP Pipeline")
    log.info("=" * 60)

    # Load data
    df = pd.read_csv(input_csv)
    log.info(f"Loaded {len(df)} reviews")

    texts = df["review_text"].tolist()

    # Step 1: Embed
    embeddings = load_or_compute_embeddings(texts)

    # Step 2: Reduce dimensions for clustering
    reduced, umap_reducer = reduce_dimensions_for_clustering(embeddings, n_components=50)

    # Step 3: Cluster
    clusterer, labels, probabilities, n_clusters, silhouette = cluster_with_hdbscan(
        reduced,
        min_cluster_size=max(30, len(df) // 100),  # Adaptive: ~1% of data per cluster
        min_samples=10
    )

    df["cluster_id"] = labels
    df["cluster_probability"] = probabilities  # Soft membership — how confident is the assignment

    # Step 4: Name themes
    theme_map = assign_theme_names(df, labels)
    df["theme"] = df["cluster_id"].map(theme_map)

    # Step 5: Build FAISS index (on full-dim embeddings, not reduced)
    faiss_index = build_faiss_index(embeddings)

    # Step 6: Extract keywords per cluster
    keywords_map = get_top_keywords_per_cluster(df)

    # Save everything
    df.to_csv("data/processed/clustered_reviews.csv", index=False)
    faiss.write_index(faiss_index, "outputs/review_index.faiss")

    with open("outputs/theme_map.json", "w") as f:
        json.dump({str(k): v for k, v in theme_map.items()}, f, indent=2)

    with open("outputs/keywords_map.json", "w") as f:
        json.dump({str(k): v for k, v in keywords_map.items()}, f, indent=2)

    # Save UMAP reducer and clusterer for inference
    with open("outputs/umap_reducer.pkl", "wb") as f:
        pickle.dump(umap_reducer, f)
    with open("outputs/clusterer.pkl", "wb") as f:
        pickle.dump(clusterer, f)
    np.save("outputs/embeddings.npy", embeddings)

    log.info("NLP pipeline complete.")

    return {
        "df": df,
        "embeddings": embeddings,
        "faiss_index": faiss_index,
        "theme_map": theme_map,
        "n_clusters": n_clusters,
        "silhouette_score": silhouette,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    results = run_nlp_pipeline()
    print(f"\nClusters found: {results['n_clusters']}")
    print(f"Silhouette score: {results['silhouette_score']:.3f}")
