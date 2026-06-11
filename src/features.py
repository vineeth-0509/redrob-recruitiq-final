"""
features.py — Feature engineering for all 5 scoring components.

Computes for each candidate:
  1. skill_fit_score       (35%) — must-have + nice-to-have skill overlap with decay
  2. temporal_decay_score  (15%) — recency-weighted skill portfolio
  3. career_score          (25%) — momentum + product-co flag + yoe fit
  4. gap_bridge_score      (10%) — learning velocity via adjacent skills
  5. redrob_signal_score   (15%) — engagement multiplier from platform signals

Also computes:
  - consulting_penalty     (multiplier, 0.0–1.0)
  - disqualifier_flags     (dict of boolean flags)
  - honeypot_flag          (True = likely honeypot, cap score)
"""

import re
import math
from datetime import date, datetime
from typing import Dict, List, Tuple, Any

from jd_parser import (
    MUST_HAVE_SKILLS, NICE_TO_HAVE_SKILLS,
    DISQUALIFIER_COMPANIES, DISQUALIFIER_INDUSTRIES,
    ADJACENT_SKILL_CLUSTERS, SENIORITY_LEVELS,
    PRODUCT_COMPANY_KEYWORDS, PREFERRED_LOCATIONS,
    KNOWN_PRODUCT_COMPANIES,
)

# Reference date for recency calculations
REFERENCE_DATE = date(2026, 6, 9)


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _lower_set(items: List[str]) -> set:
    return {s.lower() for s in items}


def _skill_matches_keyword(skill_name: str, keyword: str) -> bool:
    """Fuzzy match: skill name contains keyword or vice versa."""
    sn = skill_name.lower()
    kw = keyword.lower()
    return kw in sn or sn in kw or _token_overlap(sn, kw) >= 0.6


def _token_overlap(a: str, b: str) -> float:
    ta = set(a.split())
    tb = set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(len(ta), len(tb))


def _parse_date(s: str) -> date:
    if not s:
        return date(2000, 1, 1)
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except Exception:
        return date(2000, 1, 1)


def _months_since(d: date) -> float:
    delta = REFERENCE_DATE - d
    return max(0.0, delta.days / 30.44)


def _proficiency_weight(prof: str) -> float:
    return {"expert": 1.0, "advanced": 0.8, "intermediate": 0.5, "beginner": 0.25}.get(prof, 0.25)


def _title_seniority(title: str) -> int:
    """Infer seniority level 0-9 from job title string."""
    t = title.lower()
    best = 0
    for kw, lvl in SENIORITY_LEVELS.items():
        if kw in t:
            best = max(best, lvl)
    # Default: if has "engineer/developer/scientist" with no qualifier → level 2
    if best == 0 and any(w in t for w in ["engineer", "developer", "scientist", "analyst"]):
        best = 2
    return best


def _is_product_company(company: str, industry: str, size: str) -> bool:
    """
    True if the company looks like a product/startup vs pure services.
    Checks known product companies list first for accuracy.
    """
    co = company.lower().strip()
    ind = (industry or "").lower()

    # Known product companies — always True regardless of size/industry label
    if any(kpc in co for kpc in KNOWN_PRODUCT_COMPANIES):
        return True

    # Explicit consulting check
    if any(dc.lower() in co for dc in DISQUALIFIER_COMPANIES):
        return False
    if any(di.lower() in ind for di in DISQUALIFIER_INDUSTRIES):
        return False

    # Positive product signals in company name or industry
    product_words = [w.lower() for w in PRODUCT_COMPANY_KEYWORDS]
    if any(w in co or w in ind for w in product_words):
        return True

    # Small-medium companies not in consulting are likely product
    small_sizes = {"1-10", "11-50", "51-200", "201-500", "501-1000"}
    if size in small_sizes:
        return True

    return False


# ── Critical skill clusters for this JD (each cluster = 1 important capability) ──
CRITICAL_CLUSTERS = {
    "retrieval_infra": {
        "keywords": ["FAISS", "Elasticsearch", "Qdrant", "Milvus", "Pinecone", "Weaviate",
                     "OpenSearch", "vector database", "vector db", "vector search",
                     "approximate nearest neighbor", "ANN", "HNSW"],
        "weight": 2.5,  # highest weight — core JD requirement
    },
    "embeddings": {
        "keywords": ["embedding", "embeddings", "sentence transformer", "sentence-transformers",
                     "BERT", "dense retrieval", "semantic search", "word2vec", "GloVe", "BGE", "E5"],
        "weight": 2.5,
    },
    "ranking_eval": {
        "keywords": ["ranking", "NDCG", "MRR", "MAP", "A/B testing", "learning to rank",
                     "recommendation system", "information retrieval", "search ranking"],
        "weight": 2.0,
    },
    "llm_ml": {
        "keywords": ["LLM", "language model", "fine-tuning", "LoRA", "QLoRA", "transformers",
                     "NLP", "natural language processing", "PyTorch", "TensorFlow", "Hugging Face"],
        "weight": 1.5,
    },
    "production_ml": {
        "keywords": ["MLOps", "model deployment", "production ML", "ML pipeline", "model serving",
                     "feature engineering", "scikit-learn", "MLflow", "BentoML"],
        "weight": 1.5,
    },
    "python_engineering": {
        "keywords": ["Python", "FastAPI", "REST API", "API", "software engineering",
                     "machine learning", "deep learning", "data science"],
        "weight": 1.0,
    },
}


# ═══════════════════════════════════════════════════════════════════════════
# 1. SKILL FIT SCORE (35%)
# ═══════════════════════════════════════════════════════════════════════════

def compute_skill_fit(candidate: dict) -> Dict[str, Any]:
    """
    Score based on cluster-based overlap with JD requirements.
    
    Uses CRITICAL_CLUSTERS (6 capability areas) for normalization instead of
    flat list of 50 keywords — gives proper credit for matching the right clusters.
    """
    skills = candidate.get("skills", [])
    assessment_scores = candidate.get("redrob_signals", {}).get("skill_assessment_scores", {})

    # Build candidate skill index with quality scores
    skill_quality: Dict[str, float] = {}
    for skill in skills:
        sname = skill.get("name", "")
        prof = skill.get("proficiency", "beginner")
        endorse = skill.get("endorsements", 0)
        dur = skill.get("duration_months", 0)

        # Trust multiplier: endorsements + duration = verified skill
        trust = min(1.0,
                    0.4
                    + 0.35 * math.log1p(endorse) / math.log1p(100)
                    + 0.25 * min(dur, 60) / 60)

        prof_w = _proficiency_weight(prof)

        # Assessment boost
        assess_boost = 0.0
        for ask, ascore in assessment_scores.items():
            if _skill_matches_keyword(sname, ask):
                assess_boost = min(0.25, (ascore / 100) * 0.25)
                break

        skill_quality[sname] = min(1.2, prof_w * trust + assess_boost)

    # Score each critical cluster
    cluster_scores = {}
    matched_skills_per_cluster = {}

    for cluster_name, cluster_info in CRITICAL_CLUSTERS.items():
        cluster_kws = cluster_info["keywords"]
        best_match_score = 0.0
        matched_in_cluster = []

        for sname, quality in skill_quality.items():
            for kw in cluster_kws:
                if _skill_matches_keyword(sname, kw):
                    best_match_score = max(best_match_score, quality)
                    matched_in_cluster.append(sname)
                    break

        cluster_scores[cluster_name] = best_match_score
        matched_skills_per_cluster[cluster_name] = matched_in_cluster

    # Weighted sum across clusters
    total_weight = sum(c["weight"] for c in CRITICAL_CLUSTERS.values())
    weighted_sum = sum(
        cluster_scores[cn] * CRITICAL_CLUSTERS[cn]["weight"]
        for cn in CRITICAL_CLUSTERS
    )
    # Max possible = total_weight * 1.2 (expert skill with high trust)
    max_possible = total_weight * 1.0  # normalise against 1.0 quality
    raw_score = weighted_sum / max_possible

    # Nice-to-have bonus (small)
    nice_bonus = 0.0
    for skill in skills:
        sname = skill.get("name", "")
        for kw in NICE_TO_HAVE_SKILLS:
            if _skill_matches_keyword(sname, kw):
                nice_bonus += 0.01
                break
    nice_bonus = min(0.08, nice_bonus)

    score = min(1.0, raw_score + nice_bonus)

    # Strong penalty: no retrieval infrastructure at all
    has_retrieval = cluster_scores.get("retrieval_infra", 0) > 0
    has_embeddings = cluster_scores.get("embeddings", 0) > 0
    if not has_retrieval and not has_embeddings:
        score *= 0.45  # severe penalty — core requirement missing

    # Count total distinct must-have keywords matched
    all_matched_skills = set()
    for skills_list in matched_skills_per_cluster.values():
        all_matched_skills.update(skills_list)

    top_skills = []
    for cn in ["retrieval_infra", "embeddings", "ranking_eval", "llm_ml", "production_ml"]:
        top_skills.extend(matched_skills_per_cluster.get(cn, [])[:2])

    return {
        "score": float(np.clip(score, 0, 1)),
        "must_matched": len(all_matched_skills),
        "nice_matched": 0,
        "top_skills": list(dict.fromkeys(top_skills))[:5],  # deduplicated
        "has_retrieval": has_retrieval or has_embeddings,
        "cluster_scores": {k: round(v, 2) for k, v in cluster_scores.items()},
    }


# ═══════════════════════════════════════════════════════════════════════════
# 2. TEMPORAL SKILL DECAY (15%)
# ═══════════════════════════════════════════════════════════════════════════

def compute_temporal_decay(candidate: dict) -> Dict[str, Any]:
    """
    Skills listed under more recent roles score higher.
    Uses career history to infer approximate 'last used' date per skill.
    Decay: score *= exp(-λ × staleness_months) where λ=0.015 (~3 yr half-life)
    """
    LAMBDA = 0.015

    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])

    # Build a text-date map from career history
    # For each role: collect keywords from description + title
    # Most recent roles have smallest staleness
    role_info = []
    for role in career:
        end = _parse_date(role.get("end_date") or str(REFERENCE_DATE))
        staleness = _months_since(end)
        desc_text = (role.get("description", "") + " " + role.get("title", "")).lower()
        role_info.append((staleness, desc_text))

    role_info.sort(key=lambda x: x[0])  # most recent first

    # Assign staleness to each skill based on most recent role mentioning it
    decayed_scores = []
    for skill in skills:
        sname = skill.get("name", "")
        sname_l = sname.lower()
        prof_w = _proficiency_weight(skill.get("proficiency", "beginner"))
        dur = skill.get("duration_months", 0)

        # Find most recent role that mentions this skill
        best_staleness = None
        for staleness, desc in role_info:
            if sname_l in desc or any(t in desc for t in sname_l.split()):
                best_staleness = staleness
                break  # already sorted most-recent first

        # Fallback: use duration_months as proxy for recency
        if best_staleness is None:
            best_staleness = max(0, 24 - dur / 2)  # longer duration = less stale

        decay = math.exp(-LAMBDA * best_staleness)
        raw_score = prof_w * decay

        # Bonus for skills also present in assessment scores
        assessment_scores = candidate.get("redrob_signals", {}).get("skill_assessment_scores", {})
        for ask, ascore in assessment_scores.items():
            if _skill_matches_keyword(sname, ask) and ascore > 60:
                raw_score *= 1.15
                break

        decayed_scores.append(raw_score)

    if not decayed_scores:
        return {"score": 0.0, "avg_staleness_months": 0}

    score = min(1.0, sum(decayed_scores) / max(1, len(decayed_scores)) / 0.7)

    avg_staleness = 0.0
    if role_info:
        avg_staleness = sum(s for s, _ in role_info) / len(role_info)

    return {
        "score": float(np.clip(score, 0, 1)),
        "avg_staleness_months": round(avg_staleness, 1),
        "skill_count": len(skills),
    }


# ═══════════════════════════════════════════════════════════════════════════
# 3. CAREER SCORE (25%)
# ═══════════════════════════════════════════════════════════════════════════

def compute_career_score(candidate: dict) -> Dict[str, Any]:
    """
    Combines:
      - Career momentum: seniority growth rate
      - Product-company ratio: fraction of career at non-consulting firms
      - YOE fit: how well experience range matches 5-9 years target
      - Stability: not a title-chaser (switches every 1.5yr)
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    yoe = profile.get("years_of_experience", 0)

    # ── YOE fit ───────────────────────────────────────────────────────
    # Target: 5-9 years, ideal 6-8
    if 6 <= yoe <= 8:
        yoe_score = 1.0
    elif 5 <= yoe < 6 or 8 < yoe <= 9:
        yoe_score = 0.85
    elif 4 <= yoe < 5 or 9 < yoe <= 11:
        yoe_score = 0.65
    elif 3 <= yoe < 4 or 11 < yoe <= 14:
        yoe_score = 0.40
    else:
        yoe_score = 0.20

    # ── Career momentum ───────────────────────────────────────────────
    if not career:
        momentum = 0.3
        current_seniority = _title_seniority(profile.get("current_title", ""))
        first_seniority = 0
    else:
        sorted_career = sorted(career, key=lambda r: _parse_date(r.get("start_date", "2000-01-01")))
        first_seniority = _title_seniority(sorted_career[0].get("title", ""))
        current_seniority = _title_seniority(profile.get("current_title", ""))
        seniority_gain = current_seniority - first_seniority
        career_years = max(1, yoe)
        momentum = min(1.0, (seniority_gain * 0.5 + 1) / (1 + 0.3 * career_years) + 0.3)

    # ── Product-company ratio ──────────────────────────────────────────
    product_months = 0
    total_months = 0
    for role in career:
        dur = role.get("duration_months", 0)
        total_months += dur
        if _is_product_company(
            role.get("company", ""),
            role.get("industry", ""),
            role.get("company_size", ""),
        ):
            product_months += dur

    product_ratio = product_months / max(1, total_months)

    # Descriptions mentioning production deployments, shipped systems
    production_keywords = [
        "production", "deployed", "shipped", "launched", "scale",
        "real users", "serving", "live", "revenue", "customers",
        "retrieval", "search", "ranking", "recommendation",
    ]
    production_evidence = 0
    for role in career:
        desc = role.get("description", "").lower()
        production_evidence += sum(1 for kw in production_keywords if kw in desc)
    prod_evidence_score = min(1.0, production_evidence / 10)

    # ── Stability (anti title-chaser) ─────────────────────────────────
    job_durations = [r.get("duration_months", 0) for r in career]
    if job_durations:
        short_stints = sum(1 for d in job_durations if d < 18)
        stability = max(0.0, 1.0 - short_stints * 0.2)
    else:
        stability = 0.5

    # ── AI domain check ───────────────────────────────────────────────
    ai_keywords = ["machine learning", "ml", "ai ", "nlp", "deep learning",
                   "data science", "algorithm", "model", "neural", "embedding",
                   "retrieval", "search", "ranking", "recommendation"]
    ai_roles = 0
    for role in career:
        role_text = (role.get("title", "") + " " + role.get("description", "")).lower()
        if any(kw in role_text for kw in ai_keywords):
            ai_roles += 1
    ai_ratio = min(1.0, ai_roles / max(1, len(career)))

    # ── Combine ───────────────────────────────────────────────────────
    score = (
        yoe_score * 0.25
        + momentum * 0.20
        + product_ratio * 0.25
        + prod_evidence_score * 0.15
        + stability * 0.05
        + ai_ratio * 0.10
    )

    return {
        "score": float(np.clip(score, 0, 1)),
        "yoe": yoe,
        "yoe_score": round(yoe_score, 2),
        "momentum": round(momentum, 2),
        "product_ratio": round(product_ratio, 2),
        "ai_ratio": round(ai_ratio, 2),
        "stability": round(stability, 2),
        "current_seniority": current_seniority,
        "first_seniority": first_seniority,
        "production_evidence": production_evidence,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 4. GAP BRIDGE SCORE (10%)
# ═══════════════════════════════════════════════════════════════════════════

def compute_gap_bridge(candidate: dict) -> Dict[str, Any]:
    """
    For missing must-have skills, estimate how quickly the candidate could learn them
    by checking adjacent skills in the same cluster.

    High adjacent skill coverage → small gap → high gap bridge score.
    Also rewards: github activity, self-directed learning, variety of domains.
    """
    skills = candidate.get("skills", [])
    skill_names_lower = {s.get("name", "").lower() for s in skills}

    cluster_scores = []
    for cluster_name, cluster_skills in ADJACENT_SKILL_CLUSTERS.items():
        cluster_lower = [cs.lower() for cs in cluster_skills]
        has_count = sum(
            1 for cs in cluster_lower
            if any(_skill_matches_keyword(sn, cs) for sn in skill_names_lower)
        )
        coverage = has_count / max(1, len(cluster_skills))
        cluster_scores.append(coverage)

    avg_cluster_coverage = sum(cluster_scores) / max(1, len(cluster_scores))

    # Diversity bonus: many different skill domains = fast learner signal
    skill_diversity = min(1.0, len(skills) / 20)

    # GitHub activity = self-directed learning signal
    github_score = candidate.get("redrob_signals", {}).get("github_activity_score", -1)
    github_signal = (github_score / 100) if github_score >= 0 else 0.2

    # Certifications = structured learning
    cert_count = len(candidate.get("certifications", []))
    cert_signal = min(1.0, cert_count / 5)

    score = (
        avg_cluster_coverage * 0.55
        + skill_diversity * 0.20
        + github_signal * 0.15
        + cert_signal * 0.10
    )

    return {
        "score": float(np.clip(score, 0, 1)),
        "cluster_coverage": round(avg_cluster_coverage, 2),
        "skill_count": len(skills),
        "github_signal": round(github_signal, 2),
        "cert_count": cert_count,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 5. REDROB SIGNAL SCORE (15%)
# ═══════════════════════════════════════════════════════════════════════════

def compute_redrob_signals(candidate: dict) -> Dict[str, Any]:
    """
    Engagement and availability multiplier from platform signals.
    These are real-time behavioural signals that indicate actual hirability.
    """
    sig = candidate.get("redrob_signals", {})

    # ── Availability ──────────────────────────────────────────────────
    open_to_work = 1.0 if sig.get("open_to_work_flag", False) else 0.4

    # Recency: last active within 30d = great, 90d = ok, >6mo = bad
    last_active = _parse_date(sig.get("last_active_date", ""))
    months_since_active = _months_since(last_active)
    if months_since_active <= 1:
        recency = 1.0
    elif months_since_active <= 3:
        recency = 0.8
    elif months_since_active <= 6:
        recency = 0.6
    elif months_since_active <= 12:
        recency = 0.35
    else:
        recency = 0.10

    # Notice period (JD wants sub-30, up to 90 OK, 90+ penalised)
    notice = sig.get("notice_period_days", 60)
    if notice <= 15:
        notice_score = 1.0
    elif notice <= 30:
        notice_score = 0.95
    elif notice <= 60:
        notice_score = 0.80
    elif notice <= 90:
        notice_score = 0.60
    else:
        notice_score = 0.30

    # ── Engagement quality ────────────────────────────────────────────
    response_rate = sig.get("recruiter_response_rate", 0.0)
    response_score = min(1.0, response_rate + 0.1)  # slight boost for any responsiveness

    interview_completion = sig.get("interview_completion_rate", 0.0)

    profile_completeness = sig.get("profile_completeness_score", 0) / 100

    # Verified contact = reliable candidate
    verified = (
        (0.5 if sig.get("verified_email", False) else 0)
        + (0.5 if sig.get("verified_phone", False) else 0)
    )

    # ── Activity signals ──────────────────────────────────────────────
    github = sig.get("github_activity_score", -1)
    github_score = (github / 100) if github >= 0 else 0.3

    saved_30d = min(1.0, sig.get("saved_by_recruiters_30d", 0) / 10)  # market validation

    # ── Location fit ──────────────────────────────────────────────────
    location = candidate.get("profile", {}).get("location", "")
    country = candidate.get("profile", {}).get("country", "India")
    willing_to_relocate = sig.get("willing_to_relocate", False)
    preferred_mode = sig.get("preferred_work_mode", "flexible")

    location_score = 0.5  # default
    if any(city.lower() in location.lower() for city in PREFERRED_LOCATIONS):
        location_score = 1.0
    elif country == "India":
        location_score = 0.8 if willing_to_relocate else 0.6
    elif willing_to_relocate:
        location_score = 0.5
    else:
        location_score = 0.2

    if preferred_mode in ("remote", "flexible", "hybrid"):
        location_score = min(1.0, location_score + 0.1)

    # ── Combine ───────────────────────────────────────────────────────
    availability = (open_to_work * 0.40 + recency * 0.40 + notice_score * 0.20)
    engagement = (
        response_score * 0.35
        + interview_completion * 0.25
        + profile_completeness * 0.20
        + verified * 0.20
    )
    activity = github_score * 0.50 + saved_30d * 0.50

    score = (
        availability * 0.45
        + engagement * 0.30
        + activity * 0.10
        + location_score * 0.15
    )

    return {
        "score": float(np.clip(score, 0, 1)),
        "open_to_work": sig.get("open_to_work_flag", False),
        "months_since_active": round(months_since_active, 1),
        "notice_days": notice,
        "response_rate": round(response_rate, 2),
        "location_score": round(location_score, 2),
        "github_score": round(github_score, 2),
        "profile_completeness": round(profile_completeness, 2),
    }



# ═══════════════════════════════════════════════════════════════════════════
# KEYWORD STUFFER DETECTOR
# ═══════════════════════════════════════════════════════════════════════════

def detect_keyword_stuffer(candidate: dict) -> float:
    """
    Returns a penalty multiplier 0.3–1.0.

    Keyword stuffers claim expert/advanced AI skills but their career
    descriptions are shallow — no scale, no metrics, no production systems.
    This is one of the documented trap types in the hackathon dataset.
    """
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])

    # Count expert/advanced claims on core AI skills
    expert_ai_claims = sum(
        1 for s in skills
        if s.get("proficiency") in ("expert", "advanced")
        and any(kw in s.get("name", "").lower() for kw in [
            "python", "machine learning", "deep learning", "nlp",
            "pytorch", "tensorflow", "embedding", "transformer",
            "bert", "llm", "vector", "retrieval", "faiss", "elasticsearch"
        ])
    )

    # Depth signals: numbers, scale, production evidence in descriptions
    depth_signals = [
        "million", "billion", "crore", "lakh", "scale", "production",
        "deployed", "shipped", "launched", "live", "serving",
        "latency", "throughput", "users", "queries", "requests",
        "% improvement", "reduced", "increased", "optimized",
        "built", "designed", "architected", "led", "owned",
        "real-time", "real time", "pipeline", "system", "platform",
        "retrieval", "ranking", "search", "recommendation",
    ]
    career_text = " ".join(
        r.get("description", "") for r in career
    ).lower()
    depth_count = sum(1 for sig in depth_signals if sig in career_text)

    # Also check description length — stuffers have very short descriptions
    avg_desc_len = (
        sum(len(r.get("description", "")) for r in career)
        / max(1, len(career))
    )

    # High AI claims + shallow career = stuffer
    if expert_ai_claims >= 6 and depth_count < 2:
        return 0.30   # severe: lots of claims, almost no evidence
    elif expert_ai_claims >= 6 and depth_count < 4:
        return 0.50
    elif expert_ai_claims >= 4 and depth_count < 2:
        return 0.55
    elif expert_ai_claims >= 4 and avg_desc_len < 100:
        return 0.60   # short descriptions = no depth
    elif expert_ai_claims >= 3 and depth_count < 2:
        return 0.70

    return 1.0  # no penalty


# ═══════════════════════════════════════════════════════════════════════════
# BIAS FIREWALL
# ═══════════════════════════════════════════════════════════════════════════

def compute_bias_firewall(candidate: dict) -> Dict[str, Any]:
    """
    Compute a penalty multiplier [0, 1] and disqualifier flags.
    
    Disqualifiers reduce final score; full disqualification sets multiplier to 0.05.
    Does NOT use: institution prestige, name, religion, gender proxies.
    DOES apply: JD-specified explicit disqualifiers.
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])

    penalties = []
    flags = {}

    # ── 1. Consulting-only career ─────────────────────────────────────
    all_consulting = len(career) > 0 and all(
        any(dc.lower() in role.get("company", "").lower() for dc in DISQUALIFIER_COMPANIES)
        or any(di.lower() in (role.get("industry") or "").lower() for di in DISQUALIFIER_INDUSTRIES)
        for role in career
    )
    if all_consulting:
        penalties.append(0.35)  # severe penalty, not full disqualify (they might have redeeming skills)
        flags["consulting_only"] = True
    else:
        flags["consulting_only"] = False

    # ── 2. No AI/ML in career at all ──────────────────────────────────
    ai_career_keywords = [
        "machine learning", " ml ", "nlp", " ai ", "deep learning",
        "neural", "model", "retrieval", "search", "ranking",
        "data science", "algorithm", "embedding", "recommendation",
        "engineer", "developer", "scientist",
    ]
    career_text = " " + " ".join(
        (r.get("title", "") + " " + r.get("description", "") + " " + r.get("industry", "")).lower()
        for r in career
    ) + " "
    has_ai_career = any(kw in career_text for kw in ai_career_keywords)
    if not has_ai_career:
        penalties.append(0.45)
        flags["no_ai_career"] = True
    else:
        flags["no_ai_career"] = False

    # ── 3. Primary domain is CV/speech/robotics (not NLP/IR) ──────────
    non_nlp_skills = [
        "computer vision", "image classification", "object detection",
        "speech recognition", "speech synthesis", "robotics", "slam",
        "autonomous driving",
    ]
    nlp_ir_skills = [
        "nlp", "natural language", "information retrieval", "text",
        "retrieval", "search", "ranking", "embedding", "language model",
    ]
    non_nlp_count = sum(
        1 for s in skills
        if any(kw in s.get("name", "").lower() for kw in non_nlp_skills)
    )
    nlp_count = sum(
        1 for s in skills
        if any(kw in s.get("name", "").lower() for kw in nlp_ir_skills)
    )
    if non_nlp_count > nlp_count + 2 and nlp_count < 2:
        penalties.append(0.5)
        flags["cv_speech_primary"] = True
    else:
        flags["cv_speech_primary"] = False

    # ── 4. Title-chaser pattern: short stints AND title/seniority jumps ─
    # Don't penalise lateral moves in same domain (AI/ML career progression)
    short_stints = sum(1 for r in career if r.get("duration_months", 0) < 18)
    # Title-chaser = short stints AND moves are purely upward title hops
    # (not domain-focused engineering moves)
    ai_domain_roles = sum(
        1 for r in career
        if any(kw in (r.get("title", "") + r.get("industry", "") + r.get("description", "")).lower()
               for kw in ["ml", "ai", "nlp", "search", "retrieval", "recommendation",
                          "machine learning", "data science", "engineer"])
    )
    # Only flag if short stints AND not all in the same technical domain
    if short_stints >= 3 and len(career) >= 4 and ai_domain_roles < len(career) - 1:
        flags["title_chaser"] = True
        penalties.append(0.2)
    else:
        flags["title_chaser"] = False

    # ── 5. Wrong domain: marketing/HR/operations/legal as primary ─────
    wrong_titles = [
        "marketing", "hr ", "human resources", "operations manager",
        "content writer", "sales", "account manager", "legal",
        "business development", "product manager",
    ]
    current_title = profile.get("current_title", "").lower()
    if any(wt in current_title for wt in wrong_titles):
        # Only penalise if also no strong AI skills
        if nlp_count < 2 and non_nlp_count < 2:
            penalties.append(0.55)
            flags["wrong_domain"] = True
        else:
            flags["wrong_domain"] = False
    else:
        flags["wrong_domain"] = False

    # ── Compute multiplier ────────────────────────────────────────────
    multiplier = 1.0
    for p in penalties:
        multiplier *= p

    multiplier = max(0.03, multiplier)  # floor at 0.03 (not fully zero)

    return {
        "multiplier": float(multiplier),
        "flags": flags,
        "penalty_count": len(penalties),
    }


# ═══════════════════════════════════════════════════════════════════════════
# HONEYPOT DETECTOR
# ═══════════════════════════════════════════════════════════════════════════

def detect_honeypot(candidate: dict) -> Tuple[bool, List[str]]:
    """
    Identify candidates with subtly impossible or implausible profiles.
    Returns (is_honeypot, list_of_reasons).
    """
    reasons = []
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    profile = candidate.get("profile", {})
    yoe = profile.get("years_of_experience", 0)

    # ── 1. Experience at company before it was founded ─────────────────
    # Check for implausibly long tenures at small fictional companies
    total_career_months = sum(r.get("duration_months", 0) for r in career)
    implied_yoe_from_career = total_career_months / 12
    if yoe > 0 and abs(implied_yoe_from_career - yoe) > 5:
        reasons.append(f"YOE mismatch: profile says {yoe}y but career sums to {implied_yoe_from_career:.1f}y")

    # ── 2. Expert proficiency with 0 months duration ───────────────────
    expert_zero_dur = [
        s for s in skills
        if s.get("proficiency") == "expert" and s.get("duration_months", 0) == 0
    ]
    if len(expert_zero_dur) >= 3:
        reasons.append(f"{len(expert_zero_dur)} 'expert' skills with 0 months usage")

    # ── 3. Contradictory skills and career ────────────────────────────
    skill_names = [s.get("name", "").lower() for s in skills]
    career_text = career_text_all = " ".join(
        (r.get("title", "") + " " + r.get("description", "")).lower()
        for r in career
    )
    # Has 5+ advanced AI skills but career is entirely non-technical
    advanced_ai_skills = sum(
        1 for s in skills
        if s.get("proficiency") in ("expert", "advanced")
        and any(kw in s.get("name", "").lower()
                for kw in ["python", "ml", "deep learning", "nlp", "pytorch", "tensorflow"])
    )
    career_technical = any(kw in career_text for kw in ["engineer", "developer", "scientist", "analyst", "researcher"])
    if advanced_ai_skills >= 5 and not career_technical:
        reasons.append("Advanced AI skills with entirely non-technical career")

    # ── 4. All skills at expert level (unrealistic) ────────────────────
    if len(skills) >= 8:
        expert_count = sum(1 for s in skills if s.get("proficiency") == "expert")
        if expert_count / len(skills) > 0.8:
            reasons.append(f"{expert_count}/{len(skills)} skills at expert level")

    # ── 5. Start date paradox in career ───────────────────────────────
    for role in career:
        start = _parse_date(role.get("start_date", ""))
        end_raw = role.get("end_date")
        if end_raw:
            end = _parse_date(end_raw)
            if start > end:
                reasons.append(f"Role start > end date: {role.get('company')}")

    # ── 6. Overlapping full-time roles (impossible) ────────────────────
    active_roles = []
    for role in career:
        if not role.get("is_current", False):
            start = _parse_date(role.get("start_date", ""))
            end_raw = role.get("end_date")
            if end_raw:
                end = _parse_date(end_raw)
                active_roles.append((start, end, role.get("company", "")))
    active_roles.sort()
    for i in range(len(active_roles) - 1):
        s1, e1, co1 = active_roles[i]
        s2, e2, co2 = active_roles[i + 1]
        # Overlap of more than 3 months = suspicious
        if s2 < e1 and (e1 - s2).days > 90:
            reasons.append(f"Overlapping roles: {co1} and {co2}")
            break

    # ── 7. Impossibly high endorsements with no connections ────────────
    total_endorsements = sum(s.get("endorsements", 0) for s in skills)
    connection_count = candidate.get("redrob_signals", {}).get("connection_count", 0)
    if total_endorsements > 500 and connection_count < 10:
        reasons.append(f"Endorsements ({total_endorsements}) >> connections ({connection_count})")

    is_honeypot = len(reasons) >= 2
    return is_honeypot, reasons


# ═══════════════════════════════════════════════════════════════════════════
# MASTER FEATURE COMPUTER
# ═══════════════════════════════════════════════════════════════════════════

import numpy as np

def compute_all_features(candidate: dict) -> dict:
    """Compute all features for a single candidate. Returns full feature dict."""
    is_honeypot, honeypot_reasons = detect_honeypot(candidate)

    skill_fit = compute_skill_fit(candidate)
    temporal = compute_temporal_decay(candidate)
    career = compute_career_score(candidate)
    gap = compute_gap_bridge(candidate)
    signals = compute_redrob_signals(candidate)
    bias = compute_bias_firewall(candidate)

    # ── Weighted final score ───────────────────────────────────────────
    # Weights: skill_fit=35%, career=25%, temporal=15%, signals=15%, gap=10%
    WEIGHTS = {
        "skill_fit": 0.35,
        "career": 0.25,
        "temporal": 0.15,
        "signals": 0.15,
        "gap": 0.10,
    }
    base_score = (
        skill_fit["score"] * WEIGHTS["skill_fit"]
        + career["score"] * WEIGHTS["career"]
        + temporal["score"] * WEIGHTS["temporal"]
        + signals["score"] * WEIGHTS["signals"]
        + gap["score"] * WEIGHTS["gap"]
    )

    # Apply keyword stuffer penalty
    stuffer_multiplier = detect_keyword_stuffer(candidate)

    # Apply bias multiplier (consulting-only, wrong domain, etc.)
    final_score = base_score * bias["multiplier"] * stuffer_multiplier

    # Honeypot: hard cap at 0.05
    if is_honeypot:
        final_score = min(final_score, 0.05)

    # Semantic similarity will be added by the ranker (not here)
    return {
        "candidate_id": candidate["candidate_id"],
        "final_score": float(np.clip(final_score, 0, 1)),
        "base_score": float(np.clip(base_score, 0, 1)),
        "skill_fit": skill_fit,
        "temporal": temporal,
        "career": career,
        "gap": gap,
        "signals": signals,
        "bias": bias,
        "is_honeypot": is_honeypot,
        "honeypot_reasons": honeypot_reasons,
    }
