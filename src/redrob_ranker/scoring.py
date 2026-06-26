"""Composite scoring: combine all signals into one ranked score.

Pipeline per candidate:

    base   = Σ w_i · component_i           (role, career, skills, semantic, ...)
    base  -= Σ penalty_j                    (services-only, pure-research, ...)
    score  = clip(base, 0, 1) · behavioral_multiplier
    score  = honeypot_floor   if honeypot   (quarantine impossible profiles)

Returning the component breakdown lets `reasoning` explain *why* a candidate
landed where they did, and lets us defend every number at interview.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Config
from .features import CandidateFeatures
from .honeypot import HoneypotVerdict
from .signals import BehavioralResult


@dataclass
class ScoredCandidate:
    features: CandidateFeatures
    behavioral: BehavioralResult
    honeypot: HoneypotVerdict
    semantic_fit: float
    base_fit: float
    score: float
    components: dict[str, float]
    penalties: dict[str, float]


def score_candidate(
    feats: CandidateFeatures,
    semantic_fit: float,
    behavioral: BehavioralResult,
    honeypot: HoneypotVerdict,
    cfg: Config,
) -> ScoredCandidate:
    w = cfg.weights
    components = {
        "role_fit": w.role_fit * feats.role_fit,
        "career_evidence": w.career_evidence * feats.career_evidence,
        "skill_fit": w.skill_fit * feats.skill_fit,
        "semantic_fit": w.semantic_fit * semantic_fit,
        "experience_fit": w.experience_fit * feats.experience_fit,
        "location_fit": w.location_fit * feats.location_fit,
        "nice_to_have": w.nice_to_have * feats.nice_to_have,
        "education_fit": w.education_fit * feats.education_fit,
    }
    base = sum(components.values())

    p = cfg.penalties
    penalties: dict[str, float] = {}
    if feats.services_only:
        penalties["services_only"] = p.services_only
    if feats.pure_research:
        penalties["pure_research"] = p.pure_research
    if feats.langchain_wrapper_only:
        penalties["langchain_wrapper_only"] = p.langchain_wrapper_only
    if feats.title_chaser:
        penalties["title_chaser"] = p.title_chaser
    if feats.cv_speech_dominant:
        penalties["cv_speech_dominant"] = p.cv_speech_dominant
    if feats.stale_no_code:
        penalties["stale_no_code"] = p.stale_no_code

    base_fit = max(0.0, base - sum(penalties.values()))

    score = base_fit * behavioral.multiplier

    if honeypot.is_honeypot:
        # Quarantine: keep them strictly below any plausible real candidate, but
        # preserve a tiny ordering signal so ranks remain deterministic.
        score = cfg.honeypot_score * (1.0 - 0.5 * honeypot.score)

    score = max(0.0, min(1.0, score))
    return ScoredCandidate(
        features=feats,
        behavioral=behavioral,
        honeypot=honeypot,
        semantic_fit=semantic_fit,
        base_fit=base_fit,
        score=score,
        components=components,
        penalties=penalties,
    )
