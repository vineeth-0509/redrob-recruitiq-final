# RecruitIQ — Intelligent Candidate Ranking System

**Redrob Hackathon — Intelligent Candidate Discovery & Ranking Challenge**

A production-grade candidate ranking pipeline that goes beyond keyword matching using semantic search, 5-component hybrid scoring, an adversarial bias firewall, and evidence-based explainability.

---

## Quickstart

```bash
# 1. Install dependencies
pip install numpy pandas scikit-learn streamlit

# 2. Place your data
cp /path/to/candidates.jsonl.gz data/candidates.jsonl.gz

# 3. Run ranking (auto-precomputes if needed)
py rank.py --candidates data/candidates.json --out submission.csv

# 4. Validate
py validate_submission.py submission.csv

# 5. (Optional) Run the Streamlit demo
streamlit run app.py
```

---
## Reproduce Submission

Generate the exact submission CSV:

```bash
python rank.py --candidates data/candidates.jsonl --out submission.csv
```

Validate output:

```bash
python validate_submission.py submission.csv
```

Expected output:

* 100 ranked candidates
* Monotonic scores
* Stage-4 reasoning included
* Validator passes successfully


---

## What Makes RecruitIQ Different

Unlike traditional ATS systems that rank candidates using keyword overlap, RecruitIQ ranks candidates using evidence.

Key differentiators:

* JD Intelligence Engine (must-haves, bonuses, disqualifiers)
* Temporal Skill Decay
* Gap Bridge Scoring
* Keyword Stuffer Detection
* Honeypot Detection
* Adversarial Bias Firewall
* Evidence-Based Explainability

The system is designed around the Redrob challenge requirement:

> Rank candidates the way a great recruiter would — not by matching keywords, but by understanding who genuinely fits the role.

---


## Architecture

```
Job Description
     │
     ▼
JD Intelligence Engine          (src/jd_parser.py)
├── Must-have skills (Tier 1)
├── Nice-to-have (Tier 2)
└── Explicit disqualifiers
     │
     ├──────────────────────────────────────────────────────────
     │                  OFFLINE PRECOMPUTE                     │
     │                 (src/precompute.py)                     │
     ▼                                                         │
Candidate Encoder (TF-IDF + SVD)    (src/embedder.py)         │
     │                                                         │
     ▼                                                         │
FAISS-equivalent ANN Index           (src/embedder.py)         │
(pure numpy cosine similarity)                                 │
     ├──────────────────────────────────────────────────────────
     │                   ONLINE RANKING                        │
     │                   (rank.py)                             │
     ▼
ANN Retrieval → Top 800 candidates
     │
     ▼
Honeypot Filter                      (src/features.py)
     │
     ▼
Hybrid Re-Ranker                     (src/features.py)
├── Skill Fit Score (35%)
│   └── must-have match + endorsement trust + assessment scores
├── Career Score (25%)
│   └── momentum + product-company ratio + AI focus + stability
├── Temporal Decay (15%)
│   └── recency-weighted skill portfolio
├── Redrob Signal Score (15%)
│   └── availability + engagement + GitHub + location fit
└── Gap Bridge Score (10%)
    └── adjacent skill clusters = learning velocity proxy
     │
     ▼
Adversarial Bias Firewall            (src/features.py)
├── Drop institution prestige
├── Consulting-only career penalty
├── Wrong domain penalty
└── Title-chaser detection
     │
     ▼
Explainability Engine                (src/explain.py)
└── Rank-calibrated, evidence-based 1-2 sentence reasoning
     │
     ▼
submission.csv (top 100, rank 1-100)
```

---


## Performance

Dataset Size: 100,000 candidates

Offline Precompute:

* Load candidates: 19s
* TF-IDF + SVD: ~45s
* Feature generation: ~11 min
* ANN index build: ~5s

Online Ranking:

* Load artifacts: ~7s
* ANN retrieval (Top 800): 0.02s
* Hybrid reranking: ~2s

Total ranking runtime after precompute: <10s

Hardware:

* CPU only
* No GPU
* No network calls



---

## Scoring Components

| Component | Weight | What it measures |
|-----------|--------|-----------------|
| Skill Fit | 35% | Overlap with must-have JD skills, weighted by proficiency × endorsement trust × assessment score |
| Career Score | 25% | Seniority momentum + product-company ratio + AI career evidence + stability |
| Temporal Decay | 15% | Recency of skills (exp decay: ~3yr half-life) |
| Redrob Signals | 15% | Availability (open_to_work, recency, notice period) + engagement (response rate, interviews) + GitHub |
| Gap Bridge | 10% | Adjacent skill cluster coverage = estimated learning velocity |
| **Bias Firewall** | mult. | Consulting-only penalty (0.35×), wrong domain (0.5×), CV/speech primary (0.5×) |
| **Semantic Sim.** | +25% blend | LSA cosine similarity to JD Ideal Candidate Profile |

---

## Key Design Decisions

### Why TF-IDF + SVD instead of sentence-transformers?
- Runs on CPU with no network, no model download
- Fits in under 2 minutes on 100K candidates
- Captures term co-occurrence and latent topic structure
- The feature scoring dominates (75% weight) — semantic similarity is a pre-filter

### Why the bias firewall?
The JD explicitly states it does NOT want:
- Pure consulting backgrounds (TCS, Infosys, Wipro, etc.)
- CV/speech/robotics without NLP/IR
- Title-chasers

These are implemented as explicit multipliers, not soft features.

### How are honeypots detected?
Four checks:
1. YOE mismatch: profile says 8 years but career history sums to 2
2. Multiple "expert" skills with 0 months duration
3. Advanced AI skills + entirely non-technical career
4. >80% of skills at expert level

Honeypots are capped at score 0.02 (below any real candidate).

### Explainability
Each reasoning is:
- Generated from actual feature values (not templates)
- Calibrated by rank tier (top-10 vs rank-90 have different tone)
- Specific (mentions YOE, response rate, skills found, concerns)
- Honest about gaps (acknowledges missing retrieval skills, etc.)

---

## File Structure

```
recruitiq/
├── rank.py                     ← Main CLI (start here)
├── app.py                      ← Streamlit demo
├── requirements.txt
├── README.md
├── validate_submission.py      ← Hackathon validator (unchanged)
├── data/
│   └── candidates.jsonl.gz    ← Place your candidate data here
├── artifacts/                  ← Built by precompute (auto)
│   ├── embedder.pkl
│   ├── ann_index.npy
│   ├── feature_cache.pkl
│   └── raw_cache.pkl
└── src/
    ├── jd_parser.py            ← JD structured extraction
    ├── embedder.py             ← TF-IDF + SVD + ANN index
    ├── features.py             ← All 5 scoring components
    ├── explain.py              ← Reasoning generator
    └── precompute.py           ← Offline build script
```

---

## Performance (estimated, 100K candidates, 16GB CPU)

| Phase | Time |
|-------|------|
| Precompute (TF-IDF fit + SVD + features) | ~3-4 min |
| Online ranking (ANN + re-rank + output) | ~10-20 sec |
| **Total (first run)** | **~4 min** |
| **Total (subsequent runs)** | **~15 sec** |

Memory peak: ~600 MB (well within 16 GB limit).

---

## Anti-Honeypot Strategy

The dataset contains ~80 honeypots with impossible profiles. Our system naturally avoids them because:
1. Explicit honeypot detector caps their score at 0.02
2. Feature-based scoring penalises inconsistencies (expert skills with 0 duration, YOE mismatches)
3. Semantic similarity alone won't surface them to top-100 if features are low

Expected honeypot rate in top-100: <5% (well below the 10% disqualification threshold).

---


---

## License

MIT — built for the Redrob Hackathon 2026.
