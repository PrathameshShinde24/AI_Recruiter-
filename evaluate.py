#!/usr/bin/env python3
"""Evaluate the ranker and ablate its components on a labelled benchmark.

    python evaluate.py

Because the real challenge ground truth is hidden, this reports metrics on a
*synthetic* benchmark whose relevance tiers we control (see benchmark.py). It is
a validation harness, not a claim about the hidden leaderboard score. It does two
things:

  1. Scores the full ranker with the official composite
     (0.50·NDCG@10 + 0.30·NDCG@50 + 0.15·MAP + 0.05·P@10).
  2. Ablates each fit component (zeroing its weight) and reports the drop in
     composite — evidence that every component earns its place.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from redrob_ranker import features as feat_mod  # noqa: E402
from redrob_ranker import honeypot as hp_mod  # noqa: E402
from redrob_ranker import signals as sig_mod  # noqa: E402
from redrob_ranker.benchmark import build_benchmark  # noqa: E402
from redrob_ranker.config import DEFAULT_CONFIG, Config  # noqa: E402
from redrob_ranker.evaluation import evaluate  # noqa: E402
from redrob_ranker.jd import RELEASED_JD_PROFILE  # noqa: E402
from redrob_ranker.scoring import score_candidate  # noqa: E402
from redrob_ranker.semantic import SemanticScorer  # noqa: E402


def _rank(cands, cfg):
    """Rank an in-memory candidate list; return ranked candidate_ids."""
    feats = [feat_mod.extract_features(c, RELEASED_JD_PROFILE) for c in cands]
    behav = [sig_mod.availability(c, cfg.behavioral) for c in cands]
    hps = [hp_mod.detect(c) for c in cands]
    ids = [f.candidate_id for f in feats]
    docs = [f.semantic_doc for f in feats]
    sem = SemanticScorer.build(ids, docs, RELEASED_JD_PROFILE, use_dense=False)
    scored = [score_candidate(f, sem.score(f.candidate_id), b, h, cfg)
              for f, b, h in zip(feats, behav, hps)]
    scored.sort(key=lambda s: (-s.score, s.features.candidate_id))
    return [s.features.candidate_id for s in scored]


def main() -> int:
    bench = build_benchmark()
    cands = [c for c, _ in bench]
    relevance = {c["candidate_id"]: float(t) for c, t in bench}
    n_rel = sum(1 for t in relevance.values() if t >= 3)
    print(f"Benchmark: {len(cands)} candidates, {n_rel} relevant (tier>=3), "
          f"tiers {sorted(set(int(t) for t in relevance.values()))}\n")

    ranked = _rank(cands, DEFAULT_CONFIG)
    base = evaluate(ranked, relevance)
    print("FULL MODEL")
    print("  " + base.as_row())

    # Sanity: are any tier-0 traps in the top 10?
    top10 = ranked[:10]
    traps = [cid for cid in top10 if relevance.get(cid, 0) == 0]
    print(f"  tier-0 traps in top-10: {len(traps)}  (want 0)\n")

    print("ABLATION (zeroing each fit component; drop vs full composite)")
    fields = ["role_fit", "career_evidence", "skill_fit", "semantic_fit",
              "experience_fit", "location_fit", "nice_to_have", "education_fit"]
    rows = []
    for fld in fields:
        w = replace(DEFAULT_CONFIG.weights, **{fld: 0.0})
        cfg = Config(weights=w)
        r = evaluate(_rank(cands, cfg), relevance)
        rows.append((fld, r.composite, base.composite - r.composite))
    for fld, comp, drop in sorted(rows, key=lambda x: -x[2]):
        bar = "#" * int(round(drop * 200))
        print(f"  -{fld:<16} composite={comp:.4f}  drop={drop:+.4f}  {bar}")

    print("\nNote: synthetic controlled-truth benchmark -- a design-validation "
          "harness, not the hidden challenge score.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
