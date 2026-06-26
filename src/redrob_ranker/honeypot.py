"""Honeypot / impossible-profile detection.

The dataset seeds ~80 honeypots with "subtly impossible" profiles (the spec's
examples: 8 years at a company founded 3 years ago; 'expert' in 10 skills with 0
months used). They are forced to relevance tier 0 in the ground truth, and a
top-100 honeypot rate > 10% is an instant disqualification.

We don't hard-code the 80 ids -- we detect internal contradictions a real
recruiter would notice on a careful read. Each check returns a human-readable
reason so the signal is explainable.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass

from .config import TODAY


def _parse_date(s):
    if not s:
        return None
    try:
        return _dt.date.fromisoformat(s[:10])
    except (ValueError, TypeError):
        return None


@dataclass
class HoneypotVerdict:
    is_honeypot: bool
    score: float           # 0..1 suspicion score
    reasons: list[str]


def detect(raw: dict) -> HoneypotVerdict:
    reasons: list[str] = []
    profile = raw.get("profile", {})
    history = raw.get("career_history", []) or []
    skills = raw.get("skills", []) or []
    yoe = float(profile.get("years_of_experience", 0) or 0)

    # 1. Date sanity within each job + duration vs elapsed time.
    for job in history:
        start = _parse_date(job.get("start_date"))
        end = _parse_date(job.get("end_date"))
        dur = float(job.get("duration_months", 0) or 0)
        is_current = bool(job.get("is_current"))

        if start and end and end < start:
            reasons.append("a job ends before it starts")
        if start and start > TODAY:
            reasons.append("a job starts in the future")
        if is_current and end is not None:
            reasons.append("marked current but has an end date")
        # duration vs elapsed months
        ref_end = end or TODAY
        if start:
            elapsed = (ref_end.year - start.year) * 12 + (ref_end.month - start.month)
            if dur - elapsed > 14:  # claims far more tenure than the dates allow
                reasons.append("tenure longer than the dates allow")

    # 2. Sum of tenure vs stated years of experience (impossible over-claim).
    total_job_months = sum(float(j.get("duration_months", 0) or 0) for j in history)
    if yoe > 0 and total_job_months > (yoe * 12) + 30:
        reasons.append("career tenure far exceeds stated experience")

    # 3. 'Expert'/'advanced' skills with zero months used.
    impossible_expert = sum(
        1 for s in skills
        if s.get("proficiency") in ("expert", "advanced")
        and float(s.get("duration_months", 0) or 0) == 0
    )
    if impossible_expert >= 3:
        reasons.append(f"{impossible_expert} expert-level skills with 0 months of use")

    # 4. Skill used far longer than the entire career is impossible only when the
    #    gap is extreme (a skill predating a job is normal; +5y beyond the whole
    #    career is not). A milder version of this is also handled softly in
    #    skill_trust, so we only quarantine the egregious cases here.
    extreme_over_used = sum(
        1 for s in skills
        if yoe > 0 and float(s.get("duration_months", 0) or 0) > yoe * 12 + 60
    )
    if extreme_over_used >= 3:
        reasons.append("multiple skills used far longer than the whole career")

    # 5. Education timeline impossible (negative span).
    for e in raw.get("education", []) or []:
        sy, ey = e.get("start_year"), e.get("end_year")
        if isinstance(sy, int) and isinstance(ey, int) and ey < sy:
            reasons.append("education ends before it starts")

    # Dedup reasons.
    reasons = list(dict.fromkeys(reasons))

    # Suspicion score: any single hard contradiction is enough to quarantine.
    n = len(reasons)
    score = min(1.0, 0.6 * (1 if n >= 1 else 0) + 0.2 * max(0, n - 1))
    is_honeypot = n >= 1
    return HoneypotVerdict(is_honeypot=is_honeypot, score=score, reasons=reasons)
