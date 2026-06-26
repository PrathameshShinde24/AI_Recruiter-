"""Turn a raw candidate record into structured, scoreable features.

The goal is to read a profile the way a recruiter does: not "does the word
'embeddings' appear" but "is this person actually an ML engineer, do their jobs
show they built retrieval/ranking systems, and are their skills *trustworthy*
(endorsed, used for years, assessment-verified) rather than just listed?"
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import ontology

_PROFICIENCY = {"beginner": 0.40, "intermediate": 0.70, "advanced": 0.88, "expert": 1.0}


def normalize(text: str | None) -> str:
    return (text or "").lower().strip()


# --------------------------------------------------------------------------
# Precompiled matchers (built once at import).
#
# Phrase matching in the hot path is done with a single compiled regex
# alternation per cluster / role-family rather than hundreds of Python
# substring tests per candidate. Short tokens (<=3 chars, e.g. 'e5', 'rag',
# 'asr', 'ltr') get word-boundary guards baked into the alternation so they
# don't match inside longer words.
# --------------------------------------------------------------------------
def _phrase_pattern(phrase: str) -> str:
    esc = re.escape(phrase)
    if len(phrase) <= 3:
        return rf"(?<![a-z0-9]){esc}(?![a-z0-9])"
    return esc


def _compile_alternation(phrases: list[str]) -> "re.Pattern":
    return re.compile("|".join(_phrase_pattern(p) for p in phrases))


_CLUSTER_RE: dict[str, "re.Pattern"] = {
    cluster: _compile_alternation(phrases)
    for cluster, phrases in ontology.SKILL_CLUSTERS.items()
}
_ROLE_RE: list[tuple[str, float, "re.Pattern"]] = [
    (fam, float(ontology.ROLE_FAMILIES[fam]["score"]),
     _compile_alternation(ontology.ROLE_FAMILIES[fam]["titles"]))
    for fam in ontology.ROLE_FAMILY_ORDER
]
_BUILD_RE = _compile_alternation(ontology.BUILD_VERBS)
_SYSTEM_RE = _compile_alternation(ontology.SYSTEM_OBJECTS)
_WRAPPER_RE = _compile_alternation(ontology.SKILL_CLUSTERS["framework_wrapper"])


def contains_phrase(haystack: str, phrase: str) -> bool:
    """Substring match with light word-boundary care for short tokens.

    Retained for the low-volume call sites (location, education, etc.); the hot
    paths use the precompiled cluster/role matchers above.
    """
    if not phrase:
        return False
    if len(phrase) <= 3:  # short tokens (e.g. 'e5', 'ltr', 'rag', 'asr') need boundaries
        return re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", haystack) is not None
    return phrase in haystack


# ---------------------------------------------------------------------------
@dataclass
class CandidateFeatures:
    candidate_id: str
    name: str
    current_title: str
    years_experience: float

    role_fit: float                     # 0..1 alignment of career with target role
    dominant_family: str
    title_family: str

    career_evidence: float              # 0..1 evidence of building ranking/search/recsys
    product_company: bool               # worked at a product (non-services) company
    services_only: bool

    cluster_trust: dict[str, float]     # cluster -> trust-weighted coverage 0..1
    matched_skills: list[str]           # human-readable matched must-have skills
    skill_fit: float

    experience_fit: float
    location_fit: float
    location_str: str
    education_fit: float
    nice_to_have: float
    nice_reasons: list[str]

    # Flags driving penalties / reasoning.
    pure_research: bool
    langchain_wrapper_only: bool
    title_chaser: bool
    cv_speech_dominant: bool
    stale_no_code: bool

    semantic_doc: str                   # text used for dense / TF-IDF embedding
    raw: dict = field(repr=False, default_factory=dict)


# ---------------------------------------------------------------------------
def _classify_title(title: str) -> tuple[str, float]:
    """Return (family, base_alignment_score) for a single title string."""
    t = normalize(title)
    for fam, score, rx in _ROLE_RE:
        if rx.search(t):
            return fam, score
    return "other", 0.10  # unknown technical-ish title gets a small benefit of the doubt


def _role_fit(raw: dict) -> tuple[float, str, str]:
    """Blend current-title alignment, best career alignment, and time-in-aligned-work."""
    cur_fam, cur_score = _classify_title(raw.get("profile", {}).get("current_title", ""))

    history = raw.get("career_history", []) or []
    fam_months: dict[str, float] = {}
    best_score, best_fam = cur_score, cur_fam
    total_months = 0.0
    for job in history:
        fam, score = _classify_title(job.get("title", ""))
        months = float(job.get("duration_months", 0) or 0)
        total_months += months
        fam_months[fam] = fam_months.get(fam, 0.0) + months
        # Recency-agnostic best; we also track months for the time-weighted term.
        if score > best_score:
            best_score, best_fam = score, fam

    # Fraction of career months spent in aligned (score >= 0.5) families.
    aligned_months = sum(
        m for f, m in fam_months.items()
        if ontology.ROLE_FAMILIES.get(f, {}).get("score", 0.10) >= 0.5
    )
    time_aligned = (aligned_months / total_months) if total_months > 0 else 0.0

    role_fit = 0.55 * cur_score + 0.25 * best_score + 0.20 * time_aligned
    role_fit = max(0.0, min(1.0, role_fit))
    return role_fit, best_fam, cur_fam


def _career_evidence(raw: dict) -> tuple[float, bool, bool]:
    """Evidence the candidate has BUILT ranking/search/recsys at a product company.

    This is how a plain-language Tier-5 (no buzzword skills, but 'built a
    recommendation system at a product company') still surfaces.
    """
    history = raw.get("career_history", []) or []
    summary = normalize(raw.get("profile", {}).get("summary", ""))
    texts = [summary] + [normalize(j.get("description", "")) for j in history]

    build_hits = 0
    for txt in texts:
        if _BUILD_RE.search(txt):
            objs = len(set(_SYSTEM_RE.findall(txt)))
            if objs:
                build_hits += min(objs, 3)

    evidence = 1 - math.exp(-0.55 * build_hits)  # saturating: 1 hit ~0.42, 3 ~0.81

    # Product vs services company signal.
    companies = [normalize(raw.get("profile", {}).get("current_company", ""))]
    companies += [normalize(j.get("company", "")) for j in history]
    industries = [normalize(j.get("industry", "")) for j in history]
    industries.append(normalize(raw.get("profile", {}).get("current_industry", "")))

    def is_services(name: str, industry: str) -> bool:
        if any(s in name for s in ontology.SERVICES_FIRMS):
            return True
        return "it services" in industry or "consulting" in industry or "outsourc" in industry

    services_flags = [is_services(c, ind) for c, ind in zip(companies, industries + [""] * 5)]
    product_company = any(not f for f, c in zip(services_flags, companies) if c)
    services_only = bool(companies) and all(
        f for f, c in zip(services_flags, companies) if c
    ) and any(companies)

    # Product-company experience lifts the evidence; services-only dampens it.
    if product_company:
        evidence = min(1.0, evidence * 1.10 + 0.05)
    return evidence, product_company, services_only


def _skill_trust(raw: dict, profile) -> tuple[dict[str, float], list[str], float, bool]:
    """Trust-weighted skill coverage per cluster.

    A skill counts more when it is endorsed, used for many months, and -- the
    strongest signal -- verified by a Redrob skill-assessment score. A bare
    "expert" claim with 0 endorsements and 0 months barely counts. This is the
    skill-level defence against keyword stuffing.
    """
    skills = raw.get("skills", []) or []
    assessments = raw.get("redrob_signals", {}).get("skill_assessment_scores", {}) or {}
    assess_lower = {normalize(k): v for k, v in assessments.items()}
    yoe = float(raw.get("profile", {}).get("years_of_experience", 0) or 0)

    def skill_trust(sk: dict) -> float:
        name = normalize(sk.get("name", ""))
        prof = _PROFICIENCY.get(sk.get("proficiency", ""), 0.4)
        endo = float(sk.get("endorsements", 0) or 0)
        dur = float(sk.get("duration_months", 0) or 0)

        endo_factor = min(1.0, math.log1p(endo) / math.log1p(40))      # saturates ~40 endorsements
        dur_factor = min(1.0, dur / 36.0)                               # ~3 years => full
        # Honeypot guard: high proficiency with no time used is not credible.
        if prof >= 0.88 and dur < 1:
            prof *= 0.35
        # Used a skill longer than the whole career => not credible.
        if yoe > 0 and dur > yoe * 12 + 6:
            prof *= 0.5

        trust = prof * (0.45 + 0.30 * endo_factor + 0.25 * dur_factor)

        # Assessment verification is the gold signal: scale toward it when present.
        if name in assess_lower:
            verified = assess_lower[name] / 100.0
            trust = 0.4 * trust + 0.6 * verified
        return max(0.0, min(1.0, trust))

    cluster_totals: dict[str, float] = {c: 0.0 for c in ontology.SKILL_CLUSTERS}
    matched: list[str] = []
    must_set = set(ontology.MUST_HAVE_CLUSTERS)
    for sk in skills:
        nm = normalize(sk.get("name", ""))
        if not nm:
            continue
        hit_clusters = [c for c, rx in _CLUSTER_RE.items() if rx.search(nm)]
        if not hit_clusters:
            continue
        t = skill_trust(sk)
        for c in hit_clusters:
            cluster_totals[c] += t
            if c in must_set and t > 0.3:
                matched.append(sk.get("name", ""))
    # Saturating coverage: two solid trusted skills ~= strong cluster.
    cluster_trust = {c: 1 - math.exp(-1.1 * tot) for c, tot in cluster_totals.items()}

    # CV/speech dominance: distractor strong while NLP/IR weak.
    cv = cluster_trust.get("cv_speech_robotics", 0.0)
    nlp = cluster_trust.get("nlp_ir", 0.0)
    ret = cluster_trust.get("retrieval_embeddings", 0.0)
    cv_speech_dominant = cv >= 0.5 and nlp < 0.35 and ret < 0.35

    # skill_fit: weighted across must-haves (+ supporting), distractor ignored here.
    must = profile.must_have_clusters
    must_score = sum(cluster_trust.get(c, 0.0) for c in must) / max(1, len(must))
    supp_score = sum(cluster_trust.get(c, 0.0) for c in profile.supporting_clusters) / max(
        1, len(profile.supporting_clusters))
    skill_fit = max(0.0, min(1.0, 0.80 * must_score + 0.20 * supp_score))

    # De-duplicate matched skills preserving order.
    seen, uniq = set(), []
    for m in matched:
        if m not in seen:
            uniq.append(m)
            seen.add(m)
    return cluster_trust, uniq[:8], skill_fit, cv_speech_dominant


def _experience_fit(yoe: float, profile) -> float:
    """1.0 inside the ideal band, tapering outside; never hard-zero (JD is flexible)."""
    lo, hi = profile.exp_ideal_lo, profile.exp_ideal_hi
    if lo <= yoe <= hi:
        return 1.0
    if yoe < lo:
        # below ideal: linear down to 0.35 at 0 years, with a kink at exp_min
        if yoe >= profile.exp_min:
            return 0.85
        return max(0.30, 0.30 + 0.55 * (yoe / max(profile.exp_min, 1e-9)))
    # above ideal
    if yoe <= profile.exp_max:
        return 0.85
    over = yoe - profile.exp_max
    return max(0.45, 0.85 - 0.04 * over)  # gentle over-qualification taper


def _location_fit(raw: dict, profile) -> tuple[float, str]:
    loc = normalize(raw.get("profile", {}).get("location", ""))
    country = normalize(raw.get("profile", {}).get("country", ""))
    sig = raw.get("redrob_signals", {})
    relocate = bool(sig.get("willing_to_relocate", False))
    loc_str = raw.get("profile", {}).get("location", "") or country

    in_preferred = any(c in loc for c in profile.preferred_cities)
    in_india = profile.target_country in country or country in ("", "india")

    if in_preferred:
        return 1.0, loc_str
    if in_india:
        return (0.85 if relocate else 0.72), loc_str
    # Outside India: JD is case-by-case, no visa sponsorship.
    return (0.45 if relocate else 0.30), loc_str


def _education_fit(raw: dict) -> float:
    edu = raw.get("education", []) or []
    if not edu:
        return 0.5
    tier_score = 0.5
    field_bonus = 0.0
    for e in edu:
        tier = e.get("tier", "unknown")
        tier_score = max(tier_score, {"tier_1": 1.0, "tier_2": 0.8, "tier_3": 0.6,
                                       "tier_4": 0.5, "unknown": 0.5}.get(tier, 0.5))
        fos = normalize(e.get("field_of_study", ""))
        if any(k in fos for k in ["computer", "machine learning", "artificial intelligence",
                                  "data", "statistics", "mathematics", "electrical", "software"]):
            field_bonus = 0.15
    return min(1.0, 0.85 * tier_score + field_bonus)


def _nice_to_have(raw: dict, cluster_trust: dict, profile) -> tuple[float, list[str]]:
    reasons = []
    score = 0.0
    if cluster_trust.get("llm_finetune", 0) > 0.3:
        score += 0.35
        reasons.append("LLM fine-tuning (LoRA/PEFT)")
    # Learning-to-rank / gradient boosting.
    skills_text = " ".join(normalize(s.get("name", "")) for s in raw.get("skills", []) or [])
    if any(k in skills_text for k in ["xgboost", "lightgbm", "learning to rank", "learning-to-rank"]):
        score += 0.25
        reasons.append("learning-to-rank / gradient boosting")
    gh = float(raw.get("redrob_signals", {}).get("github_activity_score", -1) or -1)
    if gh >= 40:
        score += 0.25
        reasons.append(f"active open-source (GitHub {gh:.0f})")
    # HR-tech / marketplace industry exposure.
    inds = " ".join(normalize(j.get("industry", "")) for j in raw.get("career_history", []) or [])
    if any(k in inds for k in ["hr", "recruit", "talent", "marketplace", "staffing"]):
        score += 0.15
        reasons.append("HR-tech / marketplace exposure")
    return min(1.0, score), reasons


def _research_flags(raw: dict, dominant_family: str, product_company: bool):
    history = raw.get("career_history", []) or []
    inds = [normalize(j.get("industry", "")) for j in history]
    inds.append(normalize(raw.get("profile", {}).get("current_industry", "")))
    academic = any(any(a in i for a in ontology.ACADEMIC_INDUSTRIES) for i in inds)
    research_titles = dominant_family == "research_scientist"
    summary = normalize(raw.get("profile", {}).get("summary", ""))
    research_words = any(w in summary for w in ["research", "publication", "paper", "phd", "thesis"])
    pure_research = (research_titles or (academic and research_words)) and not product_company
    return pure_research


def _langchain_only(raw: dict, cluster_trust: dict) -> bool:
    """Recent LangChain-wrapper profile lacking deeper retrieval/ML systems depth."""
    skills_text = " ".join(normalize(s.get("name", "")) for s in raw.get("skills", []) or [])
    summary = normalize(raw.get("profile", {}).get("summary", ""))
    has_wrapper = bool(_WRAPPER_RE.search(skills_text + " " + summary))
    shallow = cluster_trust.get("ml_core", 0) < 0.3 and cluster_trust.get("ranking_eval", 0) < 0.3
    return has_wrapper and shallow


def _title_chaser(raw: dict) -> bool:
    history = sorted(
        (raw.get("career_history", []) or []),
        key=lambda j: j.get("start_date", ""),
    )
    if len(history) < 4:
        return False
    durations = [float(j.get("duration_months", 0) or 0) for j in history if not j.get("is_current")]
    if not durations:
        return False
    short = [d for d in durations if 0 < d < 18]
    avg = sum(durations) / len(durations)
    # Ascending seniority hint.
    seniority = ["associate", "junior", "engineer", "senior", "staff", "lead", "principal", "head"]
    def rank(title):
        t = normalize(title)
        return max((i for i, s in enumerate(seniority) if s in t), default=2)
    ranks = [rank(j.get("title", "")) for j in history]
    ascending = ranks == sorted(ranks) and ranks[-1] > ranks[0]
    return avg < 20 and len(short) >= 3 and ascending


def _stale_no_code(raw: dict, dominant_family: str) -> bool:
    """Senior who moved into lead/architecture and likely stopped coding (proxy)."""
    cur = normalize(raw.get("profile", {}).get("current_title", ""))
    leadish = any(k in cur for k in ["head of", "vp ", "director", "tech lead", "architect",
                                     "engineering manager", "principal"])
    yoe = float(raw.get("profile", {}).get("years_of_experience", 0) or 0)
    return leadish and yoe > 9


def build_semantic_doc(raw: dict) -> str:
    """The text representation embedded for semantic similarity."""
    p = raw.get("profile", {})
    parts = [p.get("headline", ""), p.get("summary", "")]
    parts.append(p.get("current_title", ""))
    for j in (raw.get("career_history", []) or [])[:4]:
        parts.append(f"{j.get('title','')} at {j.get('company','')}. {j.get('description','')}")
    skill_names = ", ".join(s.get("name", "") for s in (raw.get("skills", []) or [])[:25])
    parts.append("Skills: " + skill_names)
    return " ".join(x for x in parts if x).strip()


def extract_features(raw: dict, profile) -> CandidateFeatures:
    p = raw.get("profile", {})
    yoe = float(p.get("years_of_experience", 0) or 0)

    role_fit, dominant_family, title_family = _role_fit(raw)
    career_evidence, product_company, services_only = _career_evidence(raw)
    cluster_trust, matched, skill_fit, cv_speech_dominant = _skill_trust(raw, profile)
    exp_fit = _experience_fit(yoe, profile)
    loc_fit, loc_str = _location_fit(raw, profile)
    edu_fit = _education_fit(raw)
    nice, nice_reasons = _nice_to_have(raw, cluster_trust, profile)

    pure_research = _research_flags(raw, dominant_family, product_company)
    langchain_only = _langchain_only(raw, cluster_trust)
    title_chaser = _title_chaser(raw)
    stale = _stale_no_code(raw, dominant_family)

    return CandidateFeatures(
        candidate_id=raw["candidate_id"],
        name=p.get("anonymized_name", ""),
        current_title=p.get("current_title", ""),
        years_experience=yoe,
        role_fit=role_fit,
        dominant_family=dominant_family,
        title_family=title_family,
        career_evidence=career_evidence,
        product_company=product_company,
        services_only=services_only,
        cluster_trust=cluster_trust,
        matched_skills=matched,
        skill_fit=skill_fit,
        experience_fit=exp_fit,
        location_fit=loc_fit,
        location_str=loc_str,
        education_fit=edu_fit,
        nice_to_have=nice,
        nice_reasons=nice_reasons,
        pure_research=pure_research,
        langchain_wrapper_only=langchain_only,
        title_chaser=title_chaser,
        cv_speech_dominant=cv_speech_dominant,
        stale_no_code=stale,
        semantic_doc=build_semantic_doc(raw),
        raw=raw,
    )
