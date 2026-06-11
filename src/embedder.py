"""
embedder.py — Pure numpy/sklearn TF-IDF + SVD embedding engine.

No sentence-transformers needed. Uses:
  - TF-IDF vectorizer on candidate text fields
  - TruncatedSVD (LSA) to get dense 128-d semantic vectors
  - Cosine similarity for retrieval

This runs entirely offline, no network, no GPU.
At 100K candidates: ~60-90 seconds to fit + transform, ~200 MB RAM.
"""

import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from typing import List, Tuple
import re


# ── Text Cleaning ──────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Normalize text for TF-IDF."""
    if not text:
        return ""
    text = text.lower()
    # Preserve important compound terms
    text = text.replace("vector database", "vectordatabase")
    text = text.replace("vector db", "vectordb")
    text = text.replace("vector search", "vectorsearch")
    text = text.replace("machine learning", "machinelearning")
    text = text.replace("deep learning", "deeplearning")
    text = text.replace("natural language processing", "naturallanguageprocessing")
    text = text.replace("large language model", "largelanguagemodel")
    text = text.replace("retrieval augmented", "retrievalaugmented")
    text = text.replace("information retrieval", "informationretrieval")
    text = text.replace("sentence transformer", "sentencetransformer")
    text = text.replace("a/b testing", "abtesting")
    text = text.replace("learning to rank", "learningtorank")
    text = text.replace("recommendation system", "recommendationsystem")
    # Remove special chars but keep alphanumeric and spaces
    text = re.sub(r'[^a-z0-9\s_]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def candidate_to_text(candidate: dict, boost_skills: bool = True) -> str:
    """
    Convert a candidate record to a single text string for TF-IDF.
    Skills and career descriptions are weighted by repetition (boost).
    """
    parts = []
    profile = candidate.get("profile", {})

    # Profile fields (natural weight)
    parts.append(profile.get("headline", ""))
    parts.append(profile.get("summary", ""))
    parts.append(profile.get("current_title", ""))
    parts.append(profile.get("current_industry", ""))

    # Career history (key signal — descriptions weighted 2x)
    for role in candidate.get("career_history", []):
        title_text = f"{role.get('title', '')} {role.get('company', '')} {role.get('industry', '')}"
        parts.append(title_text)
        desc = role.get("description", "")
        parts.append(desc)
        if boost_skills:
            # Recent roles get extra weight (repeat description)
            if role.get("is_current") or role.get("duration_months", 0) > 24:
                parts.append(desc)

    # Skills (repeated by proficiency level for weighting)
    proficiency_repeat = {
        "expert": 4, "advanced": 3, "intermediate": 2, "beginner": 1
    }
    for skill in candidate.get("skills", []):
        name = skill.get("name", "")
        prof = skill.get("proficiency", "beginner")
        repeats = proficiency_repeat.get(prof, 1)
        if boost_skills:
            # Also boost by duration (proxy for recency/depth)
            dur = skill.get("duration_months", 0)
            if dur > 36:
                repeats += 1
        parts.extend([name] * repeats)

    # Certifications
    for cert in candidate.get("certifications", []):
        parts.append(cert.get("name", ""))
        parts.append(cert.get("issuer", ""))

    full_text = " ".join(parts)
    return clean_text(full_text)


# ── Embedder Class ─────────────────────────────────────────────────────────

class LSAEmbedder:
    """
    TF-IDF + Truncated SVD (Latent Semantic Analysis) embedder.
    
    - Fits on all candidate texts once (offline)
    - Transforms any text into a dense 128-d vector
    - Cosine similarity gives semantic match scores
    """

    def __init__(self, n_components: int = 128, n_iter: int = 10):
        self.n_components = n_components
        self.tfidf = TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 3),       # unigrams, bigrams, trigrams
            min_df=2,                  # ignore terms appearing in <2 docs
            max_df=0.90,               # ignore terms in >90% of docs
            sublinear_tf=True,         # log(1+tf) instead of raw tf
            analyzer="word",
            token_pattern=r"(?u)\b\w[\w_]*\b",
        )
        self.svd = TruncatedSVD(
            n_components=n_components,
            n_iter=n_iter,
            random_state=42,
        )
        self.fitted = False

    def fit(self, texts: List[str]) -> "LSAEmbedder":
        """Fit TF-IDF and SVD on candidate corpus."""
        print(f"  Fitting TF-IDF on {len(texts):,} documents...")
        tfidf_matrix = self.tfidf.fit_transform(texts)
        print(f"  TF-IDF matrix: {tfidf_matrix.shape}, fitting SVD...")
        self.svd.fit(tfidf_matrix)
        explained = self.svd.explained_variance_ratio_.sum()
        print(f"  SVD {self.n_components}d explains {explained:.1%} variance")
        self.fitted = True
        return self

    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform texts to L2-normalized dense vectors."""
        if not self.fitted:
            raise RuntimeError("Call fit() first.")
        tfidf_matrix = self.tfidf.transform(texts)
        dense = self.svd.transform(tfidf_matrix).astype(np.float32)
        return normalize(dense, norm="l2")

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit and transform in one pass."""
        print(f"  Fitting TF-IDF on {len(texts):,} documents...")
        tfidf_matrix = self.tfidf.fit_transform(texts)
        print(f"  TF-IDF matrix: {tfidf_matrix.shape}, fitting SVD...")
        dense = self.svd.fit_transform(tfidf_matrix).astype(np.float32)
        explained = self.svd.explained_variance_ratio_.sum()
        print(f"  SVD {self.n_components}d explains {explained:.1%} variance")
        self.fitted = True
        return normalize(dense, norm="l2")

    def save(self, path: str):
        """Persist fitted embedder to disk."""
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=4)
        print(f"  Embedder saved to {path}")

    @staticmethod
    def load(path: str) -> "LSAEmbedder":
        """Load fitted embedder from disk."""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        print(f"  Embedder loaded from {path}")
        return obj


# ── ANN Index (pure numpy — no faiss needed) ──────────────────────────────

class NumpyANNIndex:
    """
    Pure-numpy approximate nearest neighbor using matrix multiply.
    For L2-normalized vectors, cosine similarity = dot product.
    
    At 100K × 128: matmul takes ~0.1s on CPU — fast enough.
    Returns top-K indices by cosine similarity.
    """

    def __init__(self):
        self.vectors: np.ndarray = None   # shape (N, D)
        self.ids: List[str] = []

    def build(self, vectors: np.ndarray, ids: List[str]):
        """Store normalized vectors and IDs."""
        assert vectors.shape[0] == len(ids)
        self.vectors = vectors.astype(np.float32)
        self.ids = list(ids)
        print(f"  ANN index built: {len(ids):,} vectors × {vectors.shape[1]}d")

    def search(self, query: np.ndarray, k: int = 500) -> Tuple[List[str], np.ndarray]:
        """
        Return top-k (ids, scores) for a single query vector.
        query shape: (D,) — must be L2-normalized.
        """
        if self.vectors is None:
            raise RuntimeError("Call build() first.")
        # Dot product = cosine similarity (both L2-normalized)
        scores = self.vectors @ query.astype(np.float32)       # (N,)
        k = min(k, len(scores))
        top_idx = np.argpartition(scores, -k)[-k:]             # unordered top-k
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]  # sort desc
        return [self.ids[i] for i in top_idx], scores[top_idx]

    def save(self, path: str):
        data = {"vectors": self.vectors, "ids": self.ids}
        np.save(path, data, allow_pickle=True)
        print(f"  ANN index saved to {path}")

    @staticmethod
    def load(path: str) -> "NumpyANNIndex":
        data = np.load(path, allow_pickle=True).item()
        idx = NumpyANNIndex()
        idx.vectors = data["vectors"]
        idx.ids = data["ids"]
        print(f"  ANN index loaded: {len(idx.ids):,} vectors")
        return idx
