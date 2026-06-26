"""Central configuration: scoring weights, constants, paths.

Every magic number that shapes the ranking lives here so the model is
auditable and tunable in one place (important for the Stage-5
defend-your-work interview).
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
EMBEDDINGS_FILE = ARTIFACTS_DIR / "candidate_embeddings.npy"
EMBEDDING_IDS_FILE = ARTIFACTS_DIR / "candidate_ids.json"
JD_ASPECT_EMB_FILE = ARTIFACTS_DIR / "jd_aspect_embeddings.npy"

# The "today" the dataset is anchored to. The newest last_active_date in the
# released pool is 2026-05, so we anchor recency math to mid-2026.
TODAY = _dt.date(2026, 6, 17)

# Dense embedding model used by precompute_embeddings.py (offline step only).
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"


@dataclass(frozen=True)
class ScoreWeights:
    """Weights for the additive base-fit score (before behavioral multiplier).

    These intentionally favour *role + career evidence + trustworthy skills*
    over raw semantic similarity, because semantic similarity alone is what a
    naive keyword-embedding system would use -- and that is exactly the trap
    the challenge is built to punish.
    """

    role_fit: float = 0.24          # is this person actually in this line of work?
    career_evidence: float = 0.20   # have they built ranking/search/recsys for real?
    skill_fit: float = 0.18         # trustworthy must-have skills (not keyword count)
    semantic_fit: float = 0.16      # contextual relevance beyond keywords
    experience_fit: float = 0.10    # within / near the 5-9y band
    location_fit: float = 0.06      # Pune / Noida / India-relocatable
    nice_to_have: float = 0.04      # LoRA, LTR, OSS, HR-tech, distributed systems
    education_fit: float = 0.02     # tier + relevant field (minor)

    def total(self) -> float:
        return (
            self.role_fit + self.career_evidence + self.skill_fit
            + self.semantic_fit + self.experience_fit + self.location_fit
            + self.nice_to_have + self.education_fit
        )


@dataclass(frozen=True)
class PenaltyWeights:
    """Subtractive penalties derived from the JD's explicit 'do NOT want' list."""

    services_only: float = 0.16        # entire career at TCS/Infosys/etc., no product co
    pure_research: float = 0.22        # research-only, no production deployment
    langchain_wrapper_only: float = 0.12   # recent LangChain-calls-OpenAI, no ML depth
    title_chaser: float = 0.10         # job-hops every ~1.5y optimising titles
    cv_speech_dominant: float = 0.10   # CV/speech/robotics with no NLP/IR exposure
    stale_no_code: float = 0.08        # senior who stopped writing code (proxy)


@dataclass(frozen=True)
class BehavioralBounds:
    """The behavioral multiplier is bounded so availability *modifies* but never
    *dominates* genuine fit (a strong candidate with a 90-day notice still ranks)."""

    floor: float = 0.62
    ceiling: float = 1.05


@dataclass(frozen=True)
class Config:
    weights: ScoreWeights = field(default_factory=ScoreWeights)
    penalties: PenaltyWeights = field(default_factory=PenaltyWeights)
    behavioral: BehavioralBounds = field(default_factory=BehavioralBounds)

    top_k: int = 100                  # submission requires exactly 100 rows
    honeypot_score: float = 0.04      # hard floor applied to detected honeypots
    use_dense_embeddings: bool = True # auto-falls back to TF-IDF if artifacts absent

    # Blend weight between the structured base score and semantic similarity is
    # handled via ScoreWeights.semantic_fit; this flag just controls the source.


DEFAULT_CONFIG = Config()
