"""
app.py — RecruitIQ Streamlit Demo
100% local. No API calls. No external dependencies.
Pure evidence cards from your own scoring engine.
"""

import sys, os, json, time, io, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import numpy as np

try:
    import streamlit as st
except ImportError:
    print("pip install streamlit"); sys.exit(1)

from src.embedder import LSAEmbedder, NumpyANNIndex, candidate_to_text, clean_text
from src.features import compute_all_features, detect_keyword_stuffer
from src.explain import generate_reasoning
from src.jd_parser import get_requirements, ICP_TEXT

st.set_page_config(
    page_title="RecruitIQ — Intelligent Candidate Ranker",
    page_icon="🧠",
    layout="wide"
)

# ── Header ─────────────────────────────────────────────────────────────────
st.title("🧠 RecruitIQ")
st.caption("Ranks candidates the way a great recruiter would — not by keywords, but by understanding who fits the role.")
st.divider()

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Pipeline")
    st.markdown("""
**Stage 1 — Semantic Retrieval**  
TF-IDF + SVD (128-d LSA), cosine similarity

**Stage 2 — 5-Component Scoring**  
🎯 Skill Fit (35%)  
🚀 Career Score (25%)  
📅 Temporal Decay (15%)  
📡 Redrob Signals (15%)  
🌉 Gap Bridge (10%)

**Stage 3 — Bias Firewall**  
Consulting-only penalty  
Wrong domain detection  
Title-chaser filter  
Keyword stuffer detection

**Stage 4 — Honeypot Filter**  
7-rule impossible profile detector

**Stage 5 — Evidence Cards**  
Rank-calibrated, fact-based reasoning
    """)
    st.divider()
    st.success("✅ CPU only")
    st.success("✅ No network calls")
    st.success("✅ No external APIs")
    st.success("✅ Fully reproducible")

# ── File upload ────────────────────────────────────────────────────────────
st.subheader("Upload Candidates")
uploaded = st.file_uploader(
    "Upload sample_candidates.json",
    type=["json"],
    help="JSON array of candidates matching the Redrob schema"
)
top_n = st.slider("Candidates to display", 5, 50, 15)
run_btn = st.button("🚀 Rank Candidates", type="primary", disabled=(uploaded is None))

if not uploaded:
    st.info("👆 Upload sample_candidates.json to get started.")
    reqs = get_requirements()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**JD Must-Haves:**")
        for s in [
            "Production embeddings-based retrieval",
            "Vector DBs (FAISS, Qdrant, Elasticsearch)",
            "NDCG / MRR / MAP evaluation",
            "Strong Python + production ML",
            "5–9 years, product companies"
        ]:
            st.caption(f"✅ {s}")
    with c2:
        st.markdown("**Explicit Disqualifiers:**")
        for s in [
            "Consulting-only (TCS / Infosys / Wipro…)",
            "No production deployments",
            "CV / speech without NLP / IR",
            "Title-chaser (3+ jobs < 18mo)",
            "Inactive > 6 months on platform"
        ]:
            st.caption(f"✗ {s}")
    st.stop()

if not run_btn:
    st.stop()

# ── Run pipeline ───────────────────────────────────────────────────────────
with st.spinner("Parsing candidates..."):
    try:
        candidates = json.loads(uploaded.read())
        if isinstance(candidates, dict):
            candidates = [candidates]
    except Exception as e:
        st.error(f"JSON error: {e}"); st.stop()

prog = st.progress(0, "Building semantic index...")
t0 = time.time()

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

texts = [candidate_to_text(c, boost_skills=True) for c in candidates]
n_comp = min(64, max(8, len(candidates) - 2))
tfidf = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)
mat = tfidf.fit_transform(texts)
svd = TruncatedSVD(n_components=n_comp, n_iter=7, random_state=42)
vecs = normalize(svd.fit_transform(mat).astype(np.float32))

reqs = get_requirements()
jd_raw = clean_text(ICP_TEXT + " " + reqs["jd_text"] + " " + " ".join(reqs["must_have_skills"] * 3))
jd_vec = normalize(svd.transform(tfidf.transform([jd_raw])).astype(np.float32))[0]
sem_scores_arr = vecs @ jd_vec

prog.progress(40, "Scoring all candidates...")

feat_cache = {}
for c in candidates:
    try:
        feat_cache[c["candidate_id"]] = compute_all_features(c)
    except Exception:
        pass

prog.progress(80, "Ranking and generating evidence cards...")

results = []
for i, c in enumerate(candidates):
    cid = c["candidate_id"]
    feat = feat_cache.get(cid)
    if not feat:
        continue
    sem = float(sem_scores_arr[i])
    hs = sem * 0.25 + feat["final_score"] * 0.75
    if feat.get("is_honeypot"):
        hs = 0.02
    results.append((c, feat, hs, sem))

results.sort(key=lambda x: (-x[2], x[0]["candidate_id"]))

# Monotone + tie-break
prev = None
final = []
for c, feat, hs, sem in results:
    score = round(hs if prev is None else min(hs, prev), 4)
    prev = hs
    final.append((c, feat, score, sem))
final.sort(key=lambda x: (-x[2], x[0]["candidate_id"]))

elapsed = time.time() - t0
prog.progress(100, f"Done in {elapsed:.1f}s")
st.session_state["ranked"] = final

# ── Summary bar ────────────────────────────────────────────────────────────
all_scores   = [s for _, _, s, _ in final]
honeypots    = sum(1 for _, f, _, _ in final if f.get("is_honeypot"))
stuffers     = sum(1 for _, f, _, _ in final
                   if f.get("bias", {}).get("multiplier", 1.0) < 0.7)
product_cos  = sum(1 for _, f, _, _ in final if f.get("career", {}).get("product_ratio", 0) >= 0.6)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Candidates ranked", len(final))
c2.metric("Top score",         f"{max(all_scores):.4f}")
c3.metric("Avg top-10 score",  f"{sum(all_scores[:10])/min(10,len(all_scores)):.4f}")
c4.metric("Honeypots flagged", honeypots)
c5.metric("Ranked in", f"{elapsed:.1f}s")

st.divider()

# ── Evidence cards ─────────────────────────────────────────────────────────
st.subheader(f"Top {min(top_n, len(final))} Candidates — Evidence Cards")

for rank_idx, (candidate, feat, score, sem) in enumerate(final[:top_n]):
    rank  = rank_idx + 1
    p     = candidate.get("profile", {})
    sf    = feat.get("skill_fit", {})
    cf    = feat.get("career", {})
    sig   = feat.get("signals", {})
    gap   = feat.get("gap", {})
    td    = feat.get("temporal", {})
    bias  = feat.get("bias", {})
    flags = [k for k, v in bias.get("flags", {}).items() if v]

    top_skills    = sf.get("top_skills", [])
    has_retrieval = sf.get("has_retrieval", False)
    clusters      = sf.get("cluster_scores", {})
    product_ratio = cf.get("product_ratio", 0)
    open_to_work  = sig.get("open_to_work", False)
    response_rate = sig.get("response_rate", 0)
    notice_days   = sig.get("notice_days", 60)
    inactive_mo   = sig.get("months_since_active", 0)
    github        = sig.get("github_score", 0)
    cur_sen       = cf.get("current_seniority", 0)
    fst_sen       = cf.get("first_seniority", 0)

    # Tier badge
    if feat.get("is_honeypot"):
        badge, bcolor = "⚠️ HONEYPOT", "#7a1a1a"
    elif rank <= 10:
        badge, bcolor = "🟢 Top 10", "#1a4a2a"
    elif rank <= 25:
        badge, bcolor = "🔵 Strong", "#1a2a4a"
    elif rank <= 50:
        badge, bcolor = "🟡 Moderate", "#4a3a1a"
    else:
        badge, bcolor = "🔴 Borderline", "#4a1a1a"

    reasoning = generate_reasoning(candidate, feat, rank, sem)

    with st.expander(
        f"{badge}  #{rank}  **{p.get('current_title','?')}** "
        f"@ {p.get('current_company','?')}  —  score: **{score:.4f}**",
        expanded=(rank <= 5)
    ):
        col_ev, col_sc = st.columns([3, 2])

        # ── Left: Evidence ────────────────────────────────────────────────
        with col_ev:
            st.markdown(f"📍 `{p.get('location','?')}` · "
                        f"`{p.get('years_of_experience',0):.0f} yrs` · "
                        f"`{p.get('current_industry','?')}`")

            # Evidence checklist
            st.markdown("**Evidence**")
            ev_lines = []

            # Skills
            if has_retrieval and top_skills:
                from src.explain import _fmt_skill
                skill_str = ", ".join(_fmt_skill(s) for s in top_skills[:3])
                ev_lines.append(("✓", f"Retrieval skills confirmed: {skill_str}"))
            elif top_skills:
                from src.explain import _fmt_skill
                skill_str = ", ".join(_fmt_skill(s) for s in top_skills[:3])
                ev_lines.append(("~", f"Partial skill match: {skill_str}"))
            else:
                ev_lines.append(("✗", "No core skill matches found"))

            # Career
            if product_ratio >= 0.7:
                ev_lines.append(("✓", f"Product-company career ({product_ratio:.0%} of tenure)"))
            elif product_ratio >= 0.4:
                ev_lines.append(("~", f"Mixed product/services ({product_ratio:.0%} product)"))
            else:
                ev_lines.append(("✗", "Primarily services/consulting background"))

            # Trajectory
            if cur_sen - fst_sen >= 2:
                ev_lines.append(("✓", "Strong upward career trajectory"))
            elif cur_sen > fst_sen:
                ev_lines.append(("~", "Steady career growth"))

            # Production depth
            prod_ev = cf.get("production_evidence", 0)
            if prod_ev >= 5:
                ev_lines.append(("✓", "Career descriptions show production deployment depth"))
            elif prod_ev >= 2:
                ev_lines.append(("~", "Some production evidence in career history"))

            # Availability
            if open_to_work and inactive_mo <= 1:
                ev_lines.append(("✓", "Actively looking, recently active"))
            elif open_to_work:
                ev_lines.append(("~", f"Open to work but inactive {inactive_mo:.0f}mo"))
            elif inactive_mo > 6:
                ev_lines.append(("✗", f"Not active for {inactive_mo:.0f} months"))

            # Notice
            if notice_days <= 30:
                ev_lines.append(("✓", f"Short notice: {notice_days}d"))
            elif notice_days > 90:
                ev_lines.append(("✗", f"Long notice period: {notice_days}d"))

            # GitHub
            if github >= 0.6:
                ev_lines.append(("✓", f"Active GitHub contributor ({github:.0%})"))

            # Response rate
            if response_rate >= 0.75:
                ev_lines.append(("✓", f"Highly responsive to recruiters ({response_rate:.0%})"))
            elif response_rate < 0.2:
                ev_lines.append(("✗", f"Low recruiter response rate ({response_rate:.0%})"))

            for icon, text in ev_lines:
                color = "#1a7a3a" if icon == "✓" else "#7a6a1a" if icon == "~" else "#7a1a1a"
                st.markdown(
                    f'<span style="color:{color};font-weight:600">{icon}</span> {text}',
                    unsafe_allow_html=True
                )

            # Concerns
            if flags or feat.get("is_honeypot"):
                st.markdown("**Concerns**")
                flag_labels = {
                    "consulting_only":   "Consulting-only career (TCS/Infosys/Wipro)",
                    "no_ai_career":      "No AI/ML evidence in career history",
                    "cv_speech_primary": "Primary domain is CV/speech, not NLP/IR",
                    "title_chaser":      "Multiple short stints — possible title-chaser",
                    "wrong_domain":      "Current role outside AI/ML domain",
                }
                for flag in flags:
                    label = flag_labels.get(flag, flag.replace("_", " ").title())
                    st.markdown(
                        f'<span style="color:#cc4400">⚠ {label}</span>',
                        unsafe_allow_html=True
                    )
                if feat.get("is_honeypot"):
                    for r in feat.get("honeypot_reasons", []):
                        st.markdown(
                            f'<span style="color:#cc0000">🚨 {r}</span>',
                            unsafe_allow_html=True
                        )

            # Reasoning sentence
            st.info(f"💬 {reasoning}")

        # ── Right: Score breakdown ────────────────────────────────────────
        with col_sc:
            st.markdown("**Score Breakdown**")

            components = [
                ("🎯 Skill Fit",       sf.get("score", 0),  0.35),
                ("🚀 Career",          cf.get("score", 0),  0.25),
                ("📅 Temporal Decay",  td.get("score", 0),  0.15),
                ("📡 Redrob Signals",  sig.get("score", 0), 0.15),
                ("🌉 Gap Bridge",      gap.get("score", 0), 0.10),
            ]

            for label, comp_score, weight in components:
                weighted = comp_score * weight
                bar_pct  = int(comp_score * 100)
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;"
                    f"font-size:13px'><span>{label}</span>"
                    f"<span><b>{comp_score:.2f}</b> × {weight:.0%} = {weighted:.3f}</span></div>",
                    unsafe_allow_html=True
                )
                st.progress(bar_pct)

            st.divider()
            c1, c2 = st.columns(2)
            c1.metric("Final Score",   f"{score:.4f}")
            c1.metric("Semantic Sim.", f"{sem:.3f}")
            c2.metric("Skills matched", sf.get("must_matched", 0))
            c2.metric("Bias mult.",    f"{bias.get('multiplier',1):.2f}")

            # Top clusters
            if clusters:
                st.markdown("**Capability Clusters**")
                cluster_labels = {
                    "retrieval_infra": "Retrieval Infra",
                    "embeddings":      "Embeddings",
                    "ranking_eval":    "Ranking/Eval",
                    "llm_ml":          "LLM/NLP",
                    "production_ml":   "Production ML",
                    "python_engineering": "Python/Eng",
                }
                for cname, cscore in sorted(clusters.items(), key=lambda x: -x[1]):
                    label = cluster_labels.get(cname, cname)
                    bar   = int(cscore * 100)
                    st.markdown(
                        f"<div style='display:flex;justify-content:space-between;"
                        f"font-size:12px'><span>{label}</span><span>{cscore:.2f}</span></div>",
                        unsafe_allow_html=True
                    )
                    st.progress(min(bar, 100))

# ── CSV download ────────────────────────────────────────────────────────────
st.divider()
st.subheader("Download Submission CSV")
buf = io.StringIO()
w = csv.DictWriter(buf, fieldnames=["candidate_id", "rank", "score", "reasoning"])
w.writeheader()
prev2 = None
for i, (c, feat, hs, sem) in enumerate(final[:100]):
    score2 = round(hs if prev2 is None else min(hs, prev2), 4)
    prev2 = hs
    reason = generate_reasoning(c, feat, i + 1, sem)
    if len(reason) > 250: reason = reason[:247] + "..."
    w.writerow({"candidate_id": c["candidate_id"], "rank": i+1,
                "score": score2, "reasoning": reason})

st.download_button(
    "⬇️ Download submission.csv",
    buf.getvalue().encode(),
    "submission.csv",
    "text/csv"
)
st.caption(
    "Pipeline: TF-IDF + SVD semantic retrieval (25%) + "
    "5-component feature scoring (75%) + adversarial bias firewall. "
    "100% local, zero API calls."
)
