"""Behavioral availability multiplier from the 23 Redrob signals.

The JD is explicit: "a perfect-on-paper candidate who hasn't logged in for 6
months and has a 5% recruiter response rate is, for hiring purposes, not
actually available. Down-weight them appropriately."

We fold the signals into a single multiplier bounded to [floor, ceiling] so it
*modifies* fit without overpowering it -- a genuinely strong candidate with a
mediocre response rate should slip, not vanish.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass

from .config import TODAY, BehavioralBounds


def _parse_date(s):
    try:
        return _dt.date.fromisoformat(s[:10]) if s else None
    except (ValueError, TypeError):
        return None


@dataclass
class BehavioralResult:
    multiplier: float
    recency_days: int | None
    notes: list[str]      # short human-readable availability notes


def availability(raw: dict, bounds: BehavioralBounds) -> BehavioralResult:
    sig = raw.get("redrob_signals", {}) or {}
    notes: list[str] = []

    # --- Recency of activity ---
    last_active = _parse_date(sig.get("last_active_date"))
    recency_days = (TODAY - last_active).days if last_active else None
    if recency_days is None:
        recency_factor = 0.85
    elif recency_days <= 30:
        recency_factor = 1.0
    elif recency_days <= 90:
        recency_factor = 0.92
    elif recency_days <= 180:
        recency_factor = 0.82
        notes.append(f"inactive ~{recency_days}d")
    else:
        recency_factor = 0.70
        notes.append(f"inactive {recency_days}d")

    # --- Recruiter responsiveness ---
    rr = float(sig.get("recruiter_response_rate", 0.0) or 0.0)
    if rr >= 0.5:
        resp_factor = 1.0
    elif rr >= 0.3:
        resp_factor = 0.93
    elif rr >= 0.15:
        resp_factor = 0.85
        notes.append(f"low response rate {rr:.0%}")
    else:
        resp_factor = 0.74
        notes.append(f"very low response rate {rr:.0%}")

    # --- Engagement / intent ---
    eng = 1.0
    if sig.get("open_to_work_flag"):
        eng += 0.04
    else:
        eng -= 0.03
    icr = sig.get("interview_completion_rate")
    if isinstance(icr, (int, float)):
        if icr < 0.4:
            eng -= 0.05
            notes.append(f"misses interviews ({icr:.0%})")
        elif icr >= 0.8:
            eng += 0.02
    if float(sig.get("saved_by_recruiters_30d", 0) or 0) >= 5:
        eng += 0.02
    eng = max(0.88, min(1.06, eng))

    # --- Notice period (JD: sub-30 ideal, buyout to 30, 30+ raises the bar) ---
    notice = float(sig.get("notice_period_days", 0) or 0)
    if notice <= 30:
        notice_factor = 1.0
    elif notice <= 60:
        notice_factor = 0.97
    elif notice <= 90:
        notice_factor = 0.93
        notes.append(f"{int(notice)}d notice")
    else:
        notice_factor = 0.88
        notes.append(f"long notice {int(notice)}d")

    raw_mult = recency_factor * resp_factor * eng * notice_factor
    multiplier = max(bounds.floor, min(bounds.ceiling, raw_mult))
    return BehavioralResult(multiplier=multiplier, recency_days=recency_days, notes=notes)
