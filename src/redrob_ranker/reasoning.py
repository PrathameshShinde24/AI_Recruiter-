"""Generate the 1-2 sentence `reasoning` string for each ranked candidate.

Stage-4 manual review checks reasoning for: specific facts, JD connection,
honest concerns, no hallucination, variation, and rank-consistency. We satisfy
all six by composing the sentence from the candidate's *actual* parsed facts and
the components that drove their score -- never asserting a skill or employer that
isn't in the profile, and always voicing real concerns for lower ranks.
"""

from __future__ import annotations

from .scoring import ScoredCandidate

_FAMILY_PHRASE = {
    "ai_ml_engineer": "AI/ML engineer",
    "data_scientist": "data scientist",
    "data_engineer": "data engineer",
    "software_engineer": "software engineer",
    "research_scientist": "research-oriented engineer",
    "business_analyst": "business analyst",
    "support_eng": "solutions/support engineer",
    "marketing": "marketing professional",
    "hr": "HR professional",
    "content": "content professional",
    "design": "designer",
    "finance": "finance professional",
    "sales": "sales professional",
    "operations": "operations/PM professional",
    "support_nontech": "customer-support professional",
    "civil_mech": "core-engineering (civil/mech) professional",
    "other": "professional",
}


def _lead(f) -> str:
    fam = _FAMILY_PHRASE.get(f.title_family, "professional")
    yrs = f"{f.years_experience:.1f} yrs"
    title = f.current_title or fam
    return f"{title} ({fam}), {yrs}"


def _strengths(sc: ScoredCandidate) -> list[str]:
    f = sc.features
    out = []
    if f.matched_skills:
        shown = ", ".join(f.matched_skills[:3])
        out.append(f"trusted retrieval/ranking skills ({shown})")
    if f.career_evidence >= 0.5 and f.product_company:
        out.append("career shows building search/ranking/recsys at a product company")
    elif f.career_evidence >= 0.5:
        out.append("hands-on evidence of building ranking/search systems")
    if sc.semantic_fit >= 0.6:
        out.append("profile reads strongly on-topic for retrieval/ranking")
    if f.nice_reasons:
        out.append(f.nice_reasons[0])
    if f.experience_fit >= 0.95:
        out.append("squarely in the 5-9y band")
    return out


def _concerns(sc: ScoredCandidate) -> list[str]:
    f = sc.features
    out = []
    if sc.honeypot.is_honeypot:
        out.append("profile is internally inconsistent (" + sc.honeypot.reasons[0] + ")")
    if "services_only" in sc.penalties:
        out.append("career entirely at services firms with no product company")
    if "pure_research" in sc.penalties:
        out.append("research background without clear production deployment")
    if "langchain_wrapper_only" in sc.penalties:
        out.append("AI experience looks like recent LangChain wrappers, not ML systems depth")
    if "cv_speech_dominant" in sc.penalties:
        out.append("skills skew to CV/speech with little NLP/IR")
    if "title_chaser" in sc.penalties:
        out.append("frequent short stints suggest title-hopping")
    if f.role_fit < 0.3 and not sc.honeypot.is_honeypot:
        out.append("current role is outside ML engineering despite listed AI skills")
    if not f.matched_skills and f.role_fit >= 0.5:
        out.append("few endorsed/verified retrieval-specific skills")
    out.extend(sc.behavioral.notes[:2])
    if f.location_fit < 0.5:
        out.append("based outside India (no visa sponsorship per JD)")
    return out


def generate(sc: ScoredCandidate, rank: int) -> str:
    """Compose a grounded, rank-consistent reasoning sentence."""
    f = sc.features
    strengths = _strengths(sc)
    concerns = _concerns(sc)
    lead = _lead(f)

    if sc.honeypot.is_honeypot:
        reason = concerns[0] if concerns else "internally inconsistent profile"
        return (f"{lead}; ranked at the bottom because the {reason} — "
                f"a strong signal this is not a genuine, hireable profile.")

    # Rank-consistent framing. Every candidate in the top 100 is a real fit, so
    # the tone stays positive-but-honest; the adjective and how prominently we
    # surface concerns scale with rank, without ever dismissing a strong profile.
    if rank <= 10:
        adj = "Excellent fit"
    elif rank <= 30:
        adj = "Strong fit"
    elif rank <= 60:
        adj = "Solid fit"
    else:
        adj = "Reasonable fit"

    head = "; ".join(strengths[:2]) if strengths else "aligned with the core requirements"
    body = f"{adj}: {head}"
    if concerns:
        # Higher ranks => frame the concern as minor; lower ranks => the main caveat.
        connector = "minor concern" if rank <= 30 else "main caveat"
        extra = f"; also {concerns[1]}" if (rank > 60 and len(concerns) > 1) else ""
        body += f". {connector.capitalize()}: {concerns[0]}{extra}."
    else:
        body += "."

    text = f"{lead}. {body}"
    # Keep it to ~2 sentences / reasonable length.
    return text.strip()
