"""
jd_parser.py — Structured extraction of requirements from the job description.

Produces a requirements dict with:
  - must_have_skills: list of skill keywords (Tier 1 — hard gates)
  - nice_to_have_skills: list (Tier 2 — bonus signals)
  - disqualifier_companies: consulting firms explicitly mentioned
  - disqualifier_traits: patterns that lower score severely
  - seniority_target: (min_years, max_years)
  - location_preferred: list of cities
  - ideal_profile_text: concatenated JD text for embedding
  - icp_vector_text: focused text for Ideal Candidate Profile embedding
"""

JD_TEXT = """
Senior AI Engineer – Founding Team, Redrob AI, Pune/Noida, India, 5-9 years experience.

Role: Own the intelligence layer of Redrob's product — ranking, retrieval, and matching systems
for candidates and roles. Build v2 ranking using embeddings, hybrid retrieval, LLM-based re-ranking.
Set up evaluation infrastructure: NDCG, MRR, MAP, A/B testing, recruiter-feedback loops.
Long-term architecture for candidate-JD matching at scale.

MUST HAVE (hard requirements):
- Production experience with embeddings-based retrieval systems (sentence-transformers, OpenAI embeddings, BGE, E5)
- Handled embedding drift, index refresh, retrieval-quality regression in production
- Production experience with vector databases or hybrid search: Pinecone, Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS
- Strong Python, strong code quality
- Hands-on designing evaluation frameworks for ranking systems: NDCG, MRR, MAP, A/B testing

NICE TO HAVE:
- LLM fine-tuning: LoRA, QLoRA, PEFT
- Learning-to-rank models: XGBoost-based or neural
- HR-tech, recruiting tech, marketplace products experience
- Distributed systems, large-scale inference optimization
- Open-source contributions in AI/ML

DISQUALIFIERS (explicit do-not-want):
- Pure research, academic labs, no production deployment
- AI experience only from LangChain/OpenAI wrappers, under 12 months
- Senior engineer with no production code in last 18 months
- Title-chasers: switching every 1.5 years for promotions
- Framework enthusiasts without systems thinking
- ENTIRE career at TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini, Hexaware
- Primary expertise in computer vision, speech, robotics without NLP/IR
- Closed-source only, 5+ years, no external validation

Ideal candidate:
6-8 years total, 4-5 in applied ML/AI at product companies.
Shipped at least one end-to-end ranking, search, or recommendation system to real users at scale.
Strong opinions about retrieval (hybrid vs dense), evaluation (offline vs online), LLM integration.
Located in or willing to relocate to Noida or Pune.
Active on platform, looking for role.
Notice period ideally sub-30 days, up to 90 days considered.
"""

# ── Tier 1: Must-have skills (hard gates) ──────────────────────────────────
MUST_HAVE_SKILLS = [
    # Embeddings / retrieval
    "embedding", "embeddings", "sentence-transformers", "sentence transformer",
    "vector search", "semantic search", "dense retrieval", "retrieval",
    "RAG", "retrieval augmented", "information retrieval",
    # Vector DBs / search infra
    "vector database", "vector db", "FAISS", "Milvus", "Qdrant", "Pinecone",
    "Weaviate", "OpenSearch", "Elasticsearch", "hybrid search",
    "approximate nearest neighbor", "ANN", "HNSW",
    # Core ML/ranking
    "ranking", "recommendation system", "search ranking", "learning to rank",
    "LTR", "NDCG", "MRR", "MAP", "A/B testing", "evaluation framework",
    # NLP
    "NLP", "natural language processing", "text classification",
    "transformers", "BERT", "language model", "LLM",
    # Python
    "Python",
    # Production ML
    "MLOps", "model deployment", "production ML", "ML pipeline",
    "feature engineering", "fine-tuning", "LoRA", "QLoRA",
]

# ── Tier 2: Nice-to-have skills (bonus) ───────────────────────────────────
NICE_TO_HAVE_SKILLS = [
    "XGBoost", "LightGBM", "gradient boosting",
    "distributed systems", "Kubernetes", "Docker", "microservices",
    "Spark", "Kafka", "data pipeline",
    "open source", "GitHub", "PyTorch", "TensorFlow",
    "deep learning", "neural network",
    "HR tech", "talent intelligence", "marketplace",
    "Airflow", "dbt", "data engineering",
    "Redis", "PostgreSQL", "API design",
]

# ── Consulting-only penalty companies ─────────────────────────────────────
DISQUALIFIER_COMPANIES = [
    "TCS", "Tata Consultancy", "Infosys", "Wipro", "Accenture",
    "Cognizant", "Capgemini", "Hexaware", "HCL Technologies",
    "Tech Mahindra", "Mphasis", "NIIT Technologies",
    "L&T Infotech", "Mindtree",  # Mindtree is Wipro subsidiary
]

# ── Disqualifier industries (all-career check) ────────────────────────────
DISQUALIFIER_INDUSTRIES = [
    "IT Services", "IT Consulting", "Consulting", "Outsourcing",
    "Business Process Outsourcing", "BPO", "KPO",
]

# ── Skill clusters for gap-bridge calculation ─────────────────────────────
# If candidate has skills in column A but not B, gap is small (adjacent)
ADJACENT_SKILL_CLUSTERS = {
    "vector_search": [
        "FAISS", "Milvus", "Qdrant", "Pinecone", "Weaviate",
        "Elasticsearch", "OpenSearch", "vector database", "vector db",
        "approximate nearest neighbor", "HNSW", "ANN",
    ],
    "embeddings": [
        "embedding", "embeddings", "sentence-transformers",
        "BERT", "transformers", "language model", "semantic search",
        "dense retrieval", "word2vec", "GloVe",
    ],
    "ranking_eval": [
        "ranking", "NDCG", "MRR", "MAP", "A/B testing",
        "learning to rank", "LTR", "recommendation system",
        "information retrieval", "search ranking",
    ],
    "production_ml": [
        "MLOps", "model deployment", "production ML", "ML pipeline",
        "Docker", "Kubernetes", "model serving", "FastAPI",
        "feature store", "model monitoring",
    ],
    "nlp_core": [
        "NLP", "natural language processing", "text classification",
        "named entity recognition", "NER", "sentiment analysis",
        "question answering", "summarization",
    ],
    "llm_finetuning": [
        "fine-tuning", "LoRA", "QLoRA", "PEFT", "LLM",
        "instruction tuning", "RLHF", "GPT", "language model",
    ],
}

# ── Seniority level mapping (for career momentum) ─────────────────────────
SENIORITY_LEVELS = {
    # Level 1
    "intern": 0, "trainee": 0, "fresher": 0,
    # Level 2
    "junior": 1, "associate": 1, "entry": 1,
    # Level 3
    "engineer": 2, "developer": 2, "analyst": 2, "specialist": 2,
    "consultant": 2, "scientist": 2,
    # Level 4
    "senior": 3, "sr.": 3, "lead": 3, "ii": 3,
    # Level 5
    "staff": 4, "principal": 4, "tech lead": 4, "technical lead": 4,
    # Level 6
    "manager": 5, "director": 6, "vp": 7, "head": 6,
    "chief": 8, "cto": 9, "founder": 8,
}

# ── Product company signals (positive) ───────────────────────────────────
PRODUCT_COMPANY_KEYWORDS = [
    "AI", "ML", "SaaS", "platform", "startup", "product",
    "tech", "software", "fintech", "edtech", "healthtech",
    "e-commerce", "marketplace", "analytics",
]

# ── Known Indian/global product companies (never consulting) ──────────────
KNOWN_PRODUCT_COMPANIES = [
    # Indian product/startup
    "swiggy", "zomato", "flipkart", "paytm", "phonepe", "razorpay",
    "ola", "uber", "meesho", "dream11", "cred", "zepto", "blinkit",
    "nykaa", "myntra", "bigbasket", "dunzo", "urban company",
    "freshworks", "zoho", "chargebee", "clevertap", "browserstack",
    "postman", "unacademy", "byju", "vedantu", "lenskart",
    "PolicyBazaar", "policybazaar", "cars24", "spinny",
    "mad street den", "mad street", "arya.ai", "sarvam",
    "krutrim", "observe.ai", "observe ai", "murf", "suki",
    # Global product
    "google", "microsoft", "amazon", "meta", "apple", "netflix",
    "spotify", "airbnb", "stripe", "twilio", "datadog", "elastic",
    "mongodb", "databricks", "snowflake", "confluent", "pinecone",
    "hugging face", "anthropic", "openai", "cohere", "mistral",
    "linkedin", "twitter", "slack", "notion", "figma", "canva",
]

PREFERRED_LOCATIONS = [
    "Pune", "Noida", "Bangalore", "Bengaluru", "Mumbai",
    "Hyderabad", "Delhi", "NCR", "Gurgaon", "Gurugram",
    "Chennai", "India",
]

ICP_TEXT = """
Senior AI Engineer with 6-8 years experience building production search and retrieval systems.
Expert in embedding-based semantic search, vector databases (FAISS, Qdrant, Elasticsearch),
and hybrid retrieval architectures. Designed and shipped ranking systems with rigorous evaluation
using NDCG, MRR, MAP metrics and A/B testing. Strong Python engineer at product-focused companies,
not consulting firms. Experience with LLM fine-tuning, learning-to-rank models. 
Active, responsive, open to relocation to Pune or Noida, short notice period preferred.
Demonstrated career growth from engineer to senior/lead roles in AI/ML at startups or product companies.
"""


def get_requirements() -> dict:
    """Return the fully structured requirements dict."""
    return {
        "jd_text": JD_TEXT,
        "icp_text": ICP_TEXT,
        "must_have_skills": MUST_HAVE_SKILLS,
        "nice_to_have_skills": NICE_TO_HAVE_SKILLS,
        "disqualifier_companies": DISQUALIFIER_COMPANIES,
        "disqualifier_industries": DISQUALIFIER_INDUSTRIES,
        "adjacent_skill_clusters": ADJACENT_SKILL_CLUSTERS,
        "seniority_levels": SENIORITY_LEVELS,
        "product_company_keywords": PRODUCT_COMPANY_KEYWORDS,
        "preferred_locations": PREFERRED_LOCATIONS,
        "seniority_target": (5, 9),
        "ideal_yoe": (6, 8),
    }
