"""Behavioural tests: the ranker must reason, not keyword-match."""

import factories as F
from redrob_ranker import honeypot as hp
from redrob_ranker.config import DEFAULT_CONFIG
from redrob_ranker.features import extract_features
from redrob_ranker.jd import RELEASED_JD_PROFILE
from redrob_ranker.scoring import score_candidate
from redrob_ranker.signals import availability


def _score(raw, semantic=0.5):
    feats = extract_features(raw, RELEASED_JD_PROFILE)
    beh = availability(raw, DEFAULT_CONFIG.behavioral)
    verdict = hp.detect(raw)
    return score_candidate(feats, semantic, beh, verdict, DEFAULT_CONFIG)


def test_strong_fit_beats_keyword_stuffer():
    strong = _score(F.strong_fit())
    stuffer = _score(F.keyword_stuffer())
    assert strong.score > stuffer.score
    # The stuffer should be dramatically lower, not marginally.
    assert stuffer.score < 0.5 * strong.score


def test_keyword_stuffer_role_fit_is_low():
    feats = extract_features(F.keyword_stuffer(), RELEASED_JD_PROFILE)
    assert feats.role_fit < 0.2  # marketing title => near-zero role alignment
    assert feats.title_family == "marketing"


def test_honeypot_is_detected_and_quarantined():
    raw = F.honeypot()
    verdict = hp.detect(raw)
    assert verdict.is_honeypot
    assert verdict.reasons
    scored = _score(raw)
    assert scored.score <= DEFAULT_CONFIG.honeypot_score


def test_honeypot_ranks_below_strong_fit():
    assert _score(F.honeypot()).score < _score(F.strong_fit()).score


def test_skill_trust_discounts_zero_duration_expert():
    # Stuffer's must-have clusters should earn little trust despite 'expert' labels.
    feats = extract_features(F.keyword_stuffer(), RELEASED_JD_PROFILE)
    assert feats.skill_fit < 0.4


def test_unavailable_ghost_is_downweighted_but_not_zero():
    avail = _score(F.strong_fit())
    ghost = _score(F.unavailable_ghost())
    assert ghost.score < avail.score          # availability matters
    assert ghost.score > 0.4 * avail.score     # but doesn't nuke a strong profile


def test_strong_fit_has_matched_skills():
    feats = extract_features(F.strong_fit(), RELEASED_JD_PROFILE)
    assert feats.matched_skills
    assert feats.career_evidence > 0.4
    assert feats.product_company
