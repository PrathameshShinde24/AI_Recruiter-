"""End-to-end ranking pipeline.

Streams the candidate pool, extracts features + behavioral + honeypot signals,
builds the semantic backend, scores everyone, and returns the spec-valid top-100
rows (ranked, monotonic score, deterministic tie-break, grounded reasoning).

Designed for the compute budget: a single streaming pass for feature/signal
extraction, vectorised semantic scoring, then an O(N log N) sort. Peak memory is
controlled by dropping each candidate's raw JSON once its features are derived.
"""

from __future__ import annotations

import time
from pathlib import Path

from . import features as feat_mod
from . import honeypot as hp_mod
from . import reasoning as reason_mod
from . import signals as sig_mod
from .config import Config, DEFAULT_CONFIG
from .jd import RequirementProfile, RELEASED_JD_PROFILE
from .loading import iter_candidates
from .scoring import score_candidate
from .semantic import SemanticScorer


def rank_candidates(
    candidates_path: str | Path,
    cfg: Config = DEFAULT_CONFIG,
    profile: RequirementProfile = RELEASED_JD_PROFILE,
    verbose: bool = True,
) -> list[dict]:
    t0 = time.time()

    feats_list: list[feat_mod.CandidateFeatures] = []
    behav_list: list[sig_mod.BehavioralResult] = []
    hp_list: list[hp_mod.HoneypotVerdict] = []
    docs: list[str] = []
    ids: list[str] = []

    n = 0
    for raw in iter_candidates(candidates_path):
        f = feat_mod.extract_features(raw, profile)
        b = sig_mod.availability(raw, cfg.behavioral)
        h = hp_mod.detect(raw)
        f.raw = {}  # release the heavy JSON; everything needed is now derived

        feats_list.append(f)
        behav_list.append(b)
        hp_list.append(h)
        docs.append(f.semantic_doc)
        ids.append(f.candidate_id)
        n += 1
        if verbose and n % 20000 == 0:
            print(f"  ...parsed {n} candidates ({time.time()-t0:.1f}s)")

    if verbose:
        print(f"[pipeline] parsed {n} candidates in {time.time()-t0:.1f}s")

    # Semantic backend (dense if artifacts present, else TF-IDF).
    sem = SemanticScorer.build(ids, docs, profile, use_dense=cfg.use_dense_embeddings)
    docs.clear()  # free the corpus

    # Score everyone.
    scored = []
    for f, b, h in zip(feats_list, behav_list, hp_list):
        sc = score_candidate(f, sem.score(f.candidate_id), b, h, cfg)
        scored.append(sc)
    if verbose:
        print(f"[pipeline] scored {n} candidates in {time.time()-t0:.1f}s "
              f"(semantic backend: {sem.backend})")

    # Top-K by raw score, deterministic tie-break on candidate_id ascending.
    scored.sort(key=lambda s: (-s.score, s.features.candidate_id))
    top = scored[: cfg.top_k]

    # Round, then re-sort by (rounded desc, id asc) so the written CSV satisfies
    # the validator's tie rule exactly (equal scores => candidate_id ascending).
    rounded = [(round(s.score, 4), s.features.candidate_id, s) for s in top]
    rounded.sort(key=lambda r: (-r[0], r[1]))

    rows = []
    prev = None
    for rank, (rscore, cid, sc) in enumerate(rounded, start=1):
        if prev is not None:
            rscore = min(rscore, prev)  # guarantee non-increasing
        prev = rscore
        rows.append({
            "candidate_id": cid,
            "rank": rank,
            "score": rscore,
            "reasoning": reason_mod.generate(sc, rank),
        })

    honeypots_in_top = sum(1 for _, _, sc in rounded if sc.honeypot.is_honeypot)
    if verbose:
        print(f"[pipeline] top-{cfg.top_k} ready in {time.time()-t0:.1f}s; "
              f"honeypots in top-{cfg.top_k}: {honeypots_in_top} "
              f"({100*honeypots_in_top/max(1,cfg.top_k):.1f}%)")
    return rows
