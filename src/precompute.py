"""
precompute.py — Offline phase: builds embeddings, ANN index, feature cache.

Can be called directly:
    python src/precompute.py --candidates data/candidates.jsonl.gz --artifacts artifacts/

Or invoked from rank.py automatically.
"""

import sys
import os
import json
import gzip
import pickle
import time
import argparse
from pathlib import Path

import numpy as np

# Ensure src/ is importable when called directly
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)

from embedder import LSAEmbedder, NumpyANNIndex, candidate_to_text
from features import compute_all_features

BATCH_SIZE = 5000


def load_candidates(path: str):
    if not os.path.exists(path):
        alt = path[:-3] if path.endswith(".gz") else path + ".gz"
        if os.path.exists(alt):
            print(f"  Note: '{path}' not found, using '{alt}' instead.")
            path = alt
        else:
            raise FileNotFoundError(
                f"Candidates file not found: {path}\n"
                f"  Also tried: {alt}\n"
                f"  Put your candidates.jsonl (or .jsonl.gz) in the data/ folder."
            )
    p = Path(path)
    print(f"Loading {path}...")
    candidates = []
    opener = gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, "r", encoding="utf-8")
    with opener as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    candidates.append(json.loads(line))
                except Exception:
                    continue
    print(f"  {len(candidates):,} candidates loaded.")
    return candidates


def build_embeddings(candidates, artifacts_dir):
    print(f"Building text for {len(candidates):,} candidates...")
    texts = [candidate_to_text(c, boost_skills=True) for c in candidates]

    print("Fitting TF-IDF + SVD (128 dimensions)...")
    embedder = LSAEmbedder(n_components=128, n_iter=10)
    vecs = embedder.fit_transform(texts)
    embedder.save(os.path.join(artifacts_dir, "embedder.pkl"))

    ids = [c["candidate_id"] for c in candidates]
    ann = NumpyANNIndex()
    ann.build(vecs, ids)
    ann.save(os.path.join(artifacts_dir, "ann_index.npy"))

    with open(os.path.join(artifacts_dir, "candidate_ids.json"), "w") as f:
        json.dump(ids, f)
    print("Embeddings & ANN index saved.")


def build_feature_cache(candidates, artifacts_dir):
    print(f"Computing features for {len(candidates):,} candidates...")
    t0 = time.time()
    cache = {}
    n = len(candidates)
    for i, c in enumerate(candidates):
        cid = c["candidate_id"]
        try:
            cache[cid] = compute_all_features(c)
        except Exception as e:
            cache[cid] = {"candidate_id": cid, "final_score": 0.01, "base_score": 0.01,
                          "is_honeypot": False, "honeypot_reasons": [str(e)],
                          "skill_fit": {"score": 0.01, "must_matched": 0, "top_skills": [], "has_retrieval": False, "cluster_scores": {}},
                          "career": {"score": 0.01, "yoe": 0, "product_ratio": 0, "ai_ratio": 0, "current_seniority": 0, "first_seniority": 0, "production_evidence": 0, "stability": 0.5, "yoe_score": 0, "momentum": 0},
                          "temporal": {"score": 0.01, "avg_staleness_months": 0, "skill_count": 0},
                          "gap": {"score": 0.01, "cluster_coverage": 0, "skill_count": 0, "github_signal": 0, "cert_count": 0},
                          "signals": {"score": 0.01, "open_to_work": False, "response_rate": 0, "notice_days": 90, "months_since_active": 99, "github_score": 0, "location_score": 0, "profile_completeness": 0},
                          "bias": {"multiplier": 1.0, "flags": {}, "penalty_count": 0}}
        if (i + 1) % BATCH_SIZE == 0 or i == n - 1:
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 0.001)
            rem = (n - i - 1) / rate
            print(f"  {i+1:,}/{n:,}  {rate:.0f}/s  ~{rem:.0f}s left")

    path = os.path.join(artifacts_dir, "feature_cache.pkl")
    with open(path, "wb") as f:
        pickle.dump(cache, f, protocol=4)
    print(f"Feature cache saved: {len(cache):,} entries.")
    return cache


def build_raw_cache(candidates, artifacts_dir):
    raw = {c["candidate_id"]: c for c in candidates}
    path = os.path.join(artifacts_dir, "raw_cache.pkl")
    with open(path, "wb") as f:
        pickle.dump(raw, f, protocol=4)
    print(f"Raw cache saved: {len(raw):,} records.")


def main():
    parser = argparse.ArgumentParser(description="RecruitIQ offline precompute")
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--artifacts", default="artifacts/")
    args = parser.parse_args()

    os.makedirs(args.artifacts, exist_ok=True)
    t0 = time.time()
    print("=" * 60)
    print("  RecruitIQ — Offline Precompute")
    print("=" * 60)

    candidates = load_candidates(args.candidates)
    print("\n[1/3] Embeddings")
    build_embeddings(candidates, args.artifacts)
    print("\n[2/3] Features")
    build_feature_cache(candidates, args.artifacts)
    print("\n[3/3] Raw cache")
    build_raw_cache(candidates, args.artifacts)

    print(f"\nPrecompute complete in {(time.time()-t0)/60:.1f} min")
    print(f"Artifacts in: {args.artifacts}")


if __name__ == "__main__":
    main()
