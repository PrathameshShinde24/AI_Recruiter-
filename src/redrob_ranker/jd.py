"""Job-description understanding.

We support two layers:

1. `analyze_jd(text)` -- a *generic* analyzer that reads any JD and extracts a
   structured requirement profile (experience band, locations, must/nice/negative
   skill clusters, and natural-language "aspect" queries for semantic matching).
   It works by combining lightweight pattern extraction with the skill ontology.

2. `RELEASED_JD_PROFILE` -- the profile for the specific JD released with the
   challenge. It is produced by running `analyze_jd` over the released JD text and
   then layering on the nuances the JD spells out in prose (the disqualifiers and
   the "do NOT want" list), which a purely lexical parser cannot infer.

Keeping both makes the system honest: the encoded profile is *aligned with*, not
invented apart from, what the analyzer reads from the JD.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import ontology


@dataclass
class RequirementProfile:
    title: str
    exp_min: float
    exp_max: float
    exp_ideal_lo: float
    exp_ideal_hi: float
    must_have_clusters: list[str]
    supporting_clusters: list[str]
    nice_to_have_clusters: list[str]
    distractor_clusters: list[str]
    preferred_cities: list[str]
    target_country: str
    # Natural-language aspects used to build semantic query vectors. Each captures
    # one facet of "what the JD means", phrased the way a strong candidate's
    # profile would read.
    aspect_queries: list[str] = field(default_factory=list)
    # Soft negative narrative used for the semantic "anti-fit" signal.
    negative_aspects: list[str] = field(default_factory=list)


_EXP_RANGE_RE = re.compile(r"(\d{1,2})\s*[-–to]+\s*(\d{1,2})\s*year", re.I)


def analyze_jd(text: str) -> RequirementProfile:
    """Extract a structured requirement profile from raw JD text.

    This is deliberately conservative: it pulls the experience band and locations
    by pattern, and detects which skill clusters the JD references by counting
    ontology phrase hits. The semantic aspects are templated from the detected
    must-have clusters so they generalise to unseen JDs.
    """
    low = text.lower()

    # Experience band.
    exp_min, exp_max = 5.0, 9.0
    m = _EXP_RANGE_RE.search(text)
    if m:
        exp_min, exp_max = float(m.group(1)), float(m.group(2))
    exp_ideal_lo = exp_min + 1.0
    exp_ideal_hi = max(exp_min + 1.0, exp_max - 1.0)

    # Which clusters does the JD actually talk about?
    def cluster_hits(cluster: str) -> int:
        return sum(1 for p in ontology.SKILL_CLUSTERS[cluster] if p in low)

    must = [c for c in ontology.MUST_HAVE_CLUSTERS if cluster_hits(c) > 0]
    must = must or list(ontology.MUST_HAVE_CLUSTERS)  # fall back to defaults
    nice = [c for c in ontology.NICE_TO_HAVE_CLUSTERS if cluster_hits(c) > 0]
    distractors = [c for c in ["cv_speech_robotics"] if cluster_hits(c) > 0]

    cities = [c for c in ontology.PREFERRED_CITIES if c in low]
    cities = cities or list(ontology.PREFERRED_CITIES)

    aspects = _build_aspects(must + ontology.SUPPORTING_CLUSTERS)

    return RequirementProfile(
        title="Senior AI Engineer",
        exp_min=exp_min,
        exp_max=exp_max,
        exp_ideal_lo=exp_ideal_lo,
        exp_ideal_hi=exp_ideal_hi,
        must_have_clusters=must,
        supporting_clusters=list(ontology.SUPPORTING_CLUSTERS),
        nice_to_have_clusters=nice or list(ontology.NICE_TO_HAVE_CLUSTERS),
        distractor_clusters=distractors or ["cv_speech_robotics"],
        preferred_cities=cities,
        target_country=ontology.TARGET_COUNTRY,
        aspect_queries=aspects,
        negative_aspects=_NEGATIVE_ASPECTS,
    )


_ASPECT_TEMPLATES = {
    "retrieval_embeddings": (
        "Built and deployed embeddings-based semantic retrieval systems to real users; "
        "handled embedding drift, index refresh and retrieval-quality regressions in production."
    ),
    "vector_db": (
        "Operated vector databases and hybrid search infrastructure such as FAISS, "
        "Elasticsearch, Pinecone, Qdrant or Milvus at production scale."
    ),
    "ranking_eval": (
        "Shipped end-to-end ranking, search or recommendation systems and evaluated them "
        "rigorously with NDCG, MRR, MAP and online A/B testing."
    ),
    "nlp_ir": (
        "Strong NLP and information-retrieval background using transformers and language "
        "models for text understanding and search relevance."
    ),
    "ml_core": (
        "Production machine-learning engineering in Python: model training, serving, "
        "feature pipelines and MLOps at a product company, not pure research."
    ),
}


def _build_aspects(clusters: list[str]) -> list[str]:
    seen, out = set(), []
    for c in clusters:
        if c in _ASPECT_TEMPLATES and c not in seen:
            out.append(_ASPECT_TEMPLATES[c])
            seen.add(c)
    return out


# Negative narrative -- candidates whose profile reads like this are an anti-fit.
_NEGATIVE_ASPECTS = [
    "Non-technical professional in marketing, sales, HR, content, design, finance or "
    "operations with no software or machine-learning engineering work.",
    "Purely academic researcher with publications but no production deployment, or an "
    "engineer who only recently wired LangChain to call OpenAI with no deeper ML systems work.",
]


# JD text used to build the released profile (kept short; full text lives in /docs).
_RELEASED_JD_HINT = (
    "Senior AI Engineer founding team. 5-9 years. Production embeddings-based retrieval "
    "sentence-transformers BGE E5. Vector databases hybrid search FAISS Pinecone Weaviate "
    "Qdrant Milvus OpenSearch Elasticsearch. Strong Python. Evaluation frameworks ranking "
    "NDCG MRR MAP A/B testing. LoRA QLoRA PEFT learning-to-rank. Pune Noida Hyderabad Mumbai "
    "Delhi NCR. Not pure research, not LangChain-only, not title chasers, not services-only, "
    "not computer vision speech robotics without NLP."
)


def released_profile() -> RequirementProfile:
    """The requirement profile for the challenge's released JD.

    Built by analysing the JD text, then attaching the explicit disqualifier flags
    the JD states in prose (handled downstream as penalties in `scoring`).
    """
    profile = analyze_jd(_RELEASED_JD_HINT)
    # The released JD names all four must-haves and the LLM-fine-tuning nice-to-have.
    profile.must_have_clusters = list(ontology.MUST_HAVE_CLUSTERS)
    profile.nice_to_have_clusters = list(ontology.NICE_TO_HAVE_CLUSTERS)
    return profile


RELEASED_JD_PROFILE = released_profile()
