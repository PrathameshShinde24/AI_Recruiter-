"""Domain ontology: skill clusters, role families, company/location knowledge.

This is the "world knowledge" a recruiter brings to reading a profile. It lets
us classify a title into a job family, recognise that "Milvus" and "FAISS" are
both vector-DB experience, and know that TCS/Infosys are services firms.

Matching is done on lowercased, normalised text. Phrases are matched as word-ish
substrings (see features.normalize / contains_phrase).
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Skill clusters -- aligned to the JD's "things you absolutely need" section.
# Each entry is a list of phrases (lowercase) that count as evidence for that
# cluster. We deliberately separate must-have clusters from the CV/speech
# "distractor" cluster, which the JD explicitly de-prioritises.
# ---------------------------------------------------------------------------
SKILL_CLUSTERS: dict[str, list[str]] = {
    # MUST-HAVE: embeddings-based retrieval
    "retrieval_embeddings": [
        "embedding", "embeddings", "sentence-transformers", "sentence transformers",
        "sbert", "bge", "e5", "semantic search", "dense retrieval", "vector search",
        "rag", "retrieval augmented", "retrieval-augmented", "retrieval",
        "text embeddings", "openai embeddings", "nearest neighbor", "ann search",
    ],
    # MUST-HAVE: vector DB / hybrid search infra
    "vector_db": [
        "faiss", "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
        "elasticsearch", "elastic search", "pgvector", "vespa", "lucene", "solr",
        "annoy", "hnsw", "scann", "vector database", "vector db",
    ],
    # MUST-HAVE: ranking / recsys / eval
    "ranking_eval": [
        "learning to rank", "learning-to-rank", "ltr", "ranking", "ranker",
        "recommendation", "recommender", "recsys", "search relevance", "relevance",
        "ndcg", "mrr", "map@", "bm25", "ctr prediction", "a/b test", "ab testing",
        "search ranking", "personalization", "personalisation",
    ],
    # MUST-HAVE adjacent: NLP / IR depth
    "nlp_ir": [
        "nlp", "natural language", "information retrieval", "transformer",
        "transformers", "bert", "roberta", "language model", "llm", "text classification",
        "named entity", "question answering", "summarization", "tokeniz", "spacy",
        "huggingface", "hugging face", "word2vec", "tf-idf", "topic model",
    ],
    # Supporting ML core
    "ml_core": [
        "machine learning", "deep learning", "pytorch", "tensorflow", "scikit-learn",
        "sklearn", "xgboost", "lightgbm", "mlops", "model serving", "feature engineering",
        "model deployment", "inference", "mlflow", "kubeflow", "data pipeline",
        "spark", "airflow", "feature store",
    ],
    # NICE-TO-HAVE: LLM fine-tuning
    "llm_finetune": [
        "lora", "qlora", "peft", "fine-tuning", "fine tuning", "finetune",
        "instruction tuning", "rlhf", "dpo", "distillation",
    ],
    # DISTRACTOR: CV / speech / robotics (JD: respect it, but you'd relearn here)
    "cv_speech_robotics": [
        "image classification", "object detection", "computer vision", "opencv",
        "gan", "gans", "diffusion", "stable diffusion", "image generation",
        "speech recognition", "asr", "tts", "text to speech", "text-to-speech",
        "wav2vec", "robotics", "ros", "slam", "ocr", "segmentation", "pose estimation",
    ],
    # FRAMEWORK-WRAPPER signal (only-this, with no depth, is a negative)
    "framework_wrapper": [
        "langchain", "llamaindex", "llama index", "autogpt", "crewai", "haystack",
    ],
}

# Clusters that constitute the JD's hard "absolutely need" requirements.
MUST_HAVE_CLUSTERS = ["retrieval_embeddings", "vector_db", "ranking_eval", "nlp_ir"]
SUPPORTING_CLUSTERS = ["ml_core"]
NICE_TO_HAVE_CLUSTERS = ["llm_finetune"]

# ---------------------------------------------------------------------------
# Role families -- map a job title to a family and a base "alignment" score in
# [0, 1] with the target role (Senior AI Engineer building ranking/retrieval).
# This is the single most important defence against keyword-stuffers: a
# "Marketing Manager" with a perfect AI skill list scores ~0 on role alignment.
# ---------------------------------------------------------------------------
ROLE_FAMILIES: dict[str, dict] = {
    "ai_ml_engineer": {
        "score": 1.00,
        "titles": [
            "ai engineer", "ml engineer", "machine learning engineer", "applied scientist",
            "applied ml", "applied machine learning", "research engineer", "nlp engineer",
            "search engineer", "search relevance engineer", "ranking engineer",
            "recommendation engineer", "recsys", "deep learning engineer", "mlops engineer",
            "ml platform", "ai/ml", "ml scientist", "machine learning scientist",
            "ai researcher", "llm engineer",
        ],
    },
    "data_scientist": {
        "score": 0.85,
        "titles": ["data scientist", "data science", "decision scientist", "quantitative analyst"],
    },
    "data_engineer": {
        "score": 0.60,
        "titles": ["data engineer", "analytics engineer", "big data engineer", "etl developer"],
    },
    "software_engineer": {
        "score": 0.55,
        "titles": [
            "software engineer", "backend engineer", "back-end engineer", "full stack",
            "full-stack", "sde", "software developer", "developer", "platform engineer",
            "backend developer", "senior engineer", "staff engineer", "principal engineer",
        ],
    },
    "research_scientist": {
        # Gated downward by the pure-research penalty unless production evidence exists.
        "score": 0.55,
        "titles": ["research scientist", "researcher", "postdoctoral", "postdoc", "phd researcher"],
    },
    "business_analyst": {
        "score": 0.22,
        "titles": ["business analyst", "data analyst", "product analyst", "reporting analyst"],
    },
    "support_eng": {
        "score": 0.20,
        "titles": ["support engineer", "technical support", "solutions engineer", "sales engineer"],
    },
    # --- Non-aligned families: these are the keyword-stuffer trap titles. ---
    "marketing": {"score": 0.0, "titles": [
        "marketing", "growth manager", "seo", "brand manager", "social media", "content marketing"]},
    "hr": {"score": 0.0, "titles": [
        "hr manager", "human resource", "recruiter", "talent acquisition", "people ops",
        "hr business partner", "hr "]},
    "content": {"score": 0.0, "titles": [
        "content writer", "copywriter", "editor", "technical writer", "content strategist"]},
    "design": {"score": 0.0, "titles": [
        "graphic designer", "ux designer", "ui designer", "visual designer", "creative director",
        "product designer", "designer"]},
    "finance": {"score": 0.0, "titles": [
        "accountant", "accounting", "auditor", "financial analyst", "finance manager", "bookkeeper"]},
    "sales": {"score": 0.0, "titles": [
        "sales executive", "account executive", "business development", "sales manager",
        "account manager"]},
    "operations": {"score": 0.05, "titles": [
        "operations manager", "operations", "program manager", "project manager", "scrum master",
        "delivery manager", "product manager"]},
    "support_nontech": {"score": 0.0, "titles": [
        "customer support", "customer success", "customer service", "call center"]},
    "civil_mech": {"score": 0.0, "titles": [
        "civil engineer", "mechanical engineer", "electrical engineer", "structural engineer",
        "chemical engineer", "site engineer"]},
}

# Order matters for first-match wins: most specific / aligned families first.
ROLE_FAMILY_ORDER = [
    "ai_ml_engineer", "data_scientist", "research_scientist", "data_engineer",
    "civil_mech",  # check before generic 'engineer' soft matches
    "marketing", "hr", "content", "design", "finance", "sales", "support_nontech",
    "business_analyst", "support_eng", "operations", "software_engineer",
]

# ---------------------------------------------------------------------------
# Companies & locations
# ---------------------------------------------------------------------------
SERVICES_FIRMS = [
    "tcs", "tata consultancy", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mindtree", "ltimindtree", "mphasis",
    "deloitte", "ibm global", "dxc", "hexaware", "birlasoft", "persistent systems",
]

ACADEMIC_INDUSTRIES = [
    "research", "academia", "university", "education", "higher education", "research institute",
]

# JD-preferred locations (India product hubs) + relocation logic handled in scoring.
PREFERRED_CITIES = [
    "pune", "noida", "delhi", "new delhi", "gurgaon", "gurugram", "ghaziabad",
    "faridabad", "ncr", "hyderabad", "mumbai", "navi mumbai", "bangalore",
    "bengaluru",
]
TARGET_COUNTRY = "india"

# Phrases in career descriptions / summaries that evidence having actually BUILT
# the kind of system the JD cares about (the "what the JD means" signal).
BUILD_VERBS = [
    "built", "build", "shipped", "ship", "deployed", "deploy", "designed", "developed",
    "architected", "led", "owned", "implemented", "launched", "scaled", "productioniz",
    "productionis", "created",
]
SYSTEM_OBJECTS = [
    "ranking", "ranker", "search", "retrieval", "recommendation", "recommender",
    "recsys", "relevance", "embedding", "vector", "matching", "personalization",
    "personalisation", "semantic search", "nlp", "language model", "information retrieval",
]
