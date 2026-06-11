"""
rank.py — RecruitIQ main CLI ranker.

Usage:
    # Full run (precomputes if needed, then ranks):
    python rank.py --candidates data/candidates.jsonl.gz --out submission.csv

    # Use existing artifacts (fast mode ~15s):
    python rank.py --candidates data/candidates.jsonl.gz --out submission.csv --no-precompute

    # Adjust ANN depth:
    python rank.py --candidates data/candidates.jsonl.gz --out submission.csv --top-k 1000
"""

import sys
import os
import json
import gzip
import pickle
import csv
import time
import argparse

# Ensure src/ is importable
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "src"))

import numpy as np
from src.embedder import LSAEmbedder, NumpyANNIndex, candidate_to_text, clean_text
from src.features import compute_all_features
from src.explain import generate_reasoning
from src.jd_parser import get_requirements, ICP_TEXT

# ── Config ────────────────────────────────────────────────────────────────
ANN_TOP_K = 800           # ANN retrieval breadth
FINAL_TOP_N = 100         # output exactly 100
SEMANTIC_WEIGHT = 0.25    # weight for LSA cosine similarity
FEATURE_WEIGHT = 0.75     # weight for 5-component feature score


# ═══════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════

def load_candidates(path: str):
    """Load JSONL or JSONL.GZ file → list of candidate dicts.
    
    Auto-detects the file: if the given path doesn't exist but the
    other variant (.jsonl ↔ .jsonl.gz) does, uses that instead.
    """
    # Auto-detect alternate extension if given path not found
    if not os.path.exists(path):
        if path.endswith(".gz"):
            alt = path[:-3]          # try without .gz
        else:
            alt = path + ".gz"       # try with .gz
        if os.path.exists(alt):
            print(f"  Note: '{path}' not found, using '{alt}' instead.")
            path = alt
        else:
            raise FileNotFoundError(
                f"Candidates file not found: {path}\n"
                f"  Also tried: {alt}\n"
                f"  Make sure your file is in the data/ folder.\n"
                f"  Accepted filenames: candidates.jsonl  OR  candidates.jsonl.gz"
            )

    print(f"Loading candidates from {path}...")
    t = time.time()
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
    print(f"  Loaded {len(candidates):,} candidates in {time.time()-t:.1f}s")
    return candidates


# ═══════════════════════════════════════════════════════════════════════════
# Offline precompute
# ═══════════════════════════════════════════════════════════════════════════

BATCH = 5000

def _build_embeddings(candidates, artifacts_dir):
    texts = []
    print(f"  Building {len(candidates):,} text representations...")
    for c in candidates:
        texts.append(candidate_to_text(c, boost_skills=True))

    print("  Fitting TF-IDF + SVD embedder (128-d)...")
    embedder = LSAEmbedder(n_components=128, n_iter=10)
    vecs = embedder.fit_transform(texts)

    embedder.save(os.path.join(artifacts_dir, "embedder.pkl"))

    ids = [c["candidate_id"] for c in candidates]
    ann = NumpyANNIndex()
    ann.build(vecs, ids)
    ann.save(os.path.join(artifacts_dir, "ann_index.npy"))

    with open(os.path.join(artifacts_dir, "candidate_ids.json"), "w") as f:
        json.dump(ids, f)
    print(f"  Embeddings + ANN index saved.")


def _build_feature_cache(candidates, artifacts_dir):
    print(f"  Computing features for {len(candidates):,} candidates...")
    t0 = time.time()
    feature_cache = {}
    n = len(candidates)
    for i, c in enumerate(candidates):
        cid = c["candidate_id"]
        try:
            feature_cache[cid] = compute_all_features(c)
        except Exception as e:
            feature_cache[cid] = _empty_features(cid, str(e))
        if (i + 1) % BATCH == 0 or i == n - 1:
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 0.001)
            rem = (n - i - 1) / rate
            print(f"    {i+1:,}/{n:,}  ({rate:.0f}/s, ~{rem:.0f}s remaining)")
    path = os.path.join(artifacts_dir, "feature_cache.pkl")
    with open(path, "wb") as f:
        pickle.dump(feature_cache, f, protocol=4)
    print(f"  Feature cache saved ({len(feature_cache):,} entries).")
    return feature_cache


def _build_raw_cache(candidates, artifacts_dir):
    print(f"  Caching {len(candidates):,} raw records...")
    raw = {c["candidate_id"]: c for c in candidates}
    with open(os.path.join(artifacts_dir, "raw_cache.pkl"), "wb") as f:
        pickle.dump(raw, f, protocol=4)
    print("  Raw cache saved.")


def _empty_features(cid, err=""):
    return {
        "candidate_id": cid,
        "final_score": 0.01, "base_score": 0.01,
        "skill_fit": {"score": 0.01, "must_matched": 0, "top_skills": [],
                      "has_retrieval": False, "cluster_scores": {}},
        "career": {"score": 0.01, "yoe": 0, "product_ratio": 0, "ai_ratio": 0,
                   "current_seniority": 0, "first_seniority": 0,
                   "production_evidence": 0, "stability": 0.5,
                   "yoe_score": 0, "momentum": 0},
        "temporal": {"score": 0.01, "avg_staleness_months": 0, "skill_count": 0},
        "gap": {"score": 0.01, "cluster_coverage": 0, "skill_count": 0,
                "github_signal": 0, "cert_count": 0},
        "signals": {"score": 0.01, "open_to_work": False, "response_rate": 0,
                    "notice_days": 90, "months_since_active": 99,
                    "github_score": 0, "location_score": 0, "profile_completeness": 0},
        "bias": {"multiplier": 1.0, "flags": {}, "penalty_count": 0},
        "is_honeypot": False, "honeypot_reasons": [err],
    }


def run_precompute(candidates_path, artifacts_dir):
    """Full offline precompute."""
    os.makedirs(artifacts_dir, exist_ok=True)
    candidates = load_candidates(candidates_path)
    print("\n[1/3] Building embeddings...")
    _build_embeddings(candidates, artifacts_dir)
    print("\n[2/3] Computing features...")
    _build_feature_cache(candidates, artifacts_dir)
    print("\n[3/3] Caching raw records...")
    _build_raw_cache(candidates, artifacts_dir)


def artifacts_exist(artifacts_dir):
    required = ["embedder.pkl", "ann_index.npy", "feature_cache.pkl", "raw_cache.pkl"]
    return all(os.path.exists(os.path.join(artifacts_dir, f)) for f in required)


# ═══════════════════════════════════════════════════════════════════════════
# Online ranking
# ═══════════════════════════════════════════════════════════════════════════

def load_artifacts(artifacts_dir):
    print("Loading artifacts...")
    t = time.time()
    embedder = LSAEmbedder.load(os.path.join(artifacts_dir, "embedder.pkl"))
    ann = NumpyANNIndex.load(os.path.join(artifacts_dir, "ann_index.npy"))
    with open(os.path.join(artifacts_dir, "feature_cache.pkl"), "rb") as f:
        feat_cache = pickle.load(f)
    with open(os.path.join(artifacts_dir, "raw_cache.pkl"), "rb") as f:
        raw_cache = pickle.load(f)
    print(f"  Loaded {len(feat_cache):,} candidates in {time.time()-t:.1f}s")
    return embedder, ann, feat_cache, raw_cache


def embed_jd(embedder):
    reqs = get_requirements()
    jd_query = (
        reqs["icp_text"] + "\n"
        + reqs["jd_text"] + "\n"
        + " ".join(reqs["must_have_skills"] * 3)
    )
    vec = embedder.transform([clean_text(jd_query)])[0]
    print(f"  JD embedding: shape={vec.shape}, norm={np.linalg.norm(vec):.3f}")
    return vec


def hybrid_score(cid, sem_score, feat_cache):
    feat = feat_cache.get(cid)
    if feat is None:
        return 0.0
    if feat.get("is_honeypot", False):
        return 0.02
    feat_score = feat.get("final_score", 0.0)
    return float(np.clip(sem_score * SEMANTIC_WEIGHT + feat_score * FEATURE_WEIGHT, 0, 1))


def rank_and_generate(retrieved_ids, sem_scores, feat_cache, raw_cache, top_n):
    """Hybrid re-rank and generate submission rows."""
    print(f"Hybrid re-ranking {len(retrieved_ids)} candidates...")

    # Score all retrieved candidates
    scored = []
    for cid, sem_sc in zip(retrieved_ids, sem_scores):
        hs = hybrid_score(cid, float(sem_sc), feat_cache)
        scored.append((cid, hs, float(sem_sc)))

    # Step 1: sort by raw score desc, candidate_id asc
    scored.sort(key=lambda x: (-x[1], x[0]))

    # Step 2: take top_n, apply monotone clamp, round immediately
    # Rounding HERE (before the final sort) is the key fix — it ensures
    # equal rounded scores are discovered early so tie-break sort works.
    top = scored[:top_n]
    prev_score = None
    clamped = []
    for cid, hs, sem_sc in top:
        raw = hs if prev_score is None else min(hs, prev_score)
        score_rounded = round(raw, 4)
        prev_score = raw          # clamp against unrounded to stay conservative
        clamped.append((cid, score_rounded, sem_sc))

    # Step 3: re-sort on the ROUNDED score so tie groups are correct
    # Within equal rounded scores: candidate_id ascending (validator rule)
    clamped.sort(key=lambda x: (-x[1], x[0]))

    # Step 4: build output rows
    rows = []
    for rank_idx, (cid, score, sem_sc) in enumerate(clamped):
        candidate = raw_cache.get(cid) or {"candidate_id": cid, "profile": {},
                                            "career_history": [], "skills": [], "redrob_signals": {}}
        features = feat_cache.get(cid) or _empty_features(cid)
        reasoning = generate_reasoning(candidate, features, rank_idx + 1, sem_sc)
        if len(reasoning) > 250:
            reasoning = reasoning[:247] + "..."
        rows.append({
            "candidate_id": cid,
            "rank": rank_idx + 1,
            "score": score,
            "reasoning": reasoning,
        })

    return rows


def write_csv(rows, out_path):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Written {len(rows)} rows → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════
# CLI main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="RecruitIQ — Intelligent Candidate Ranker",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # First run (auto-precomputes ~3-4 min, then ranks ~15s):
  python rank.py --candidates data/candidates.jsonl.gz --out submission.csv

  # Re-run quickly using saved artifacts:
  python rank.py --candidates data/candidates.jsonl.gz --out submission.csv --no-precompute

  # Custom ANN depth:
  python rank.py --candidates data/candidates.jsonl.gz --out submission.csv --top-k 1000
        """
    )
    parser.add_argument("--candidates", required=True,
                        help="Path to candidates.jsonl or candidates.jsonl.gz")
    parser.add_argument("--out", default="submission.csv",
                        help="Output CSV path (default: submission.csv)")
    parser.add_argument("--artifacts", default="artifacts/",
                        help="Artifacts directory (default: artifacts/)")
    parser.add_argument("--no-precompute", action="store_true",
                        help="Skip precompute — assume artifacts already exist")
    parser.add_argument("--top-k", type=int, default=ANN_TOP_K,
                        help=f"ANN retrieval depth (default: {ANN_TOP_K})")
    args = parser.parse_args()

    t_total = time.time()
    print("=" * 60)
    print("  RecruitIQ — Intelligent Candidate Ranker")
    print("=" * 60)

    # Step 0 — Precompute if needed
    if not args.no_precompute and not artifacts_exist(args.artifacts):
        print("\n[PRECOMPUTE] Artifacts not found — building now...")
        t_pre = time.time()
        run_precompute(args.candidates, args.artifacts)
        print(f"[PRECOMPUTE] Done in {(time.time()-t_pre)/60:.1f} min\n")
    elif args.no_precompute:
        print("Skipping precompute (--no-precompute).")

    # Step 1 — Load
    embedder, ann, feat_cache, raw_cache = load_artifacts(args.artifacts)

    # Step 2 — Embed JD
    print("Embedding job description...")
    jd_vec = embed_jd(embedder)

    # Step 3 — ANN retrieval
    print(f"ANN retrieval: top {args.top_k}...")
    t_ann = time.time()
    retrieved_ids, sem_scores = ann.search(jd_vec, k=args.top_k)
    print(f"  Retrieved {len(retrieved_ids):,} candidates in {time.time()-t_ann:.3f}s")

    # Step 4 — Rank + generate
    rows = rank_and_generate(retrieved_ids, sem_scores, feat_cache, raw_cache, FINAL_TOP_N)

    # Step 5 — Write CSV
    write_csv(rows, args.out)

    total = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"  Complete in {total:.1f}s  |  Output: {args.out}")
    print(f"{'='*60}")

    # Summary
    scores = [r["score"] for r in rows]
    print(f"\nScore range: {min(scores):.4f} – {max(scores):.4f}")
    print("Top 5:")
    for r in rows[:5]:
        print(f"  #{r['rank']} {r['candidate_id']} ({r['score']:.4f}): {r['reasoning'][:85]}...")

    return 0


if __name__ == "__main__":
    sys.exit(main())
