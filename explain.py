#!/usr/bin/env python3
"""Explain *why* a candidate scored the way they did — full decomposition.

    python explain.py --candidates ./sample_input.jsonl --candidate CAND_0012345
    python explain.py --candidates ./sample_input.jsonl --top 5

Prints the weighted fit components, penalties, behavioral multiplier, honeypot
verdict and final score for one candidate (or the top-N). Built for auditing
reasoning quality and for walking through the architecture at the Stage-5
interview — every number is traceable to the profile.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from redrob_ranker import features as feat_mod  # noqa: E402
from redrob_ranker import honeypot as hp_mod  # noqa: E402
from redrob_ranker import reasoning as reason_mod  # noqa: E402
from redrob_ranker import signals as sig_mod  # noqa: E402
from redrob_ranker.config import DEFAULT_CONFIG  # noqa: E402
from redrob_ranker.jd import RELEASED_JD_PROFILE  # noqa: E402
from redrob_ranker.loading import iter_candidates  # noqa: E402
from redrob_ranker.scoring import score_candidate  # noqa: E402
from redrob_ranker.semantic import SemanticScorer  # noqa: E402


def _bar(v, width=24):
    return "#" * int(round(max(0.0, min(1.0, v)) * width))


def _explain(sc, rank=None):
    f = sc.features
    head = f"  {f.candidate_id}  |  {f.current_title}  |  {f.years_experience:.1f}y  |  {f.location_str}"
    print("\n" + "=" * 78)
    print(head + (f"   (rank {rank})" if rank else ""))
    print("=" * 78)
    if sc.honeypot.is_honeypot:
        print(f"  !! HONEYPOT — quarantined. Reasons: {'; '.join(sc.honeypot.reasons)}")
    print(f"  role family: {f.title_family} (role_fit raw {f.role_fit:.2f})   "
          f"product_company={f.product_company}")
    print(f"  matched must-have skills: {', '.join(f.matched_skills) or '(none trusted)'}")
    print("\n  WEIGHTED FIT COMPONENTS")
    for name, val in sorted(sc.components.items(), key=lambda x: -x[1]):
        print(f"    {name:<16} {val:6.3f}  {_bar(val / 0.24)}")
    print(f"    {'base (sum)':<16} {sum(sc.components.values()):6.3f}")
    if sc.penalties:
        print("\n  PENALTIES")
        for name, val in sc.penalties.items():
            print(f"    -{name:<15} {val:6.3f}")
    print(f"\n  semantic_fit raw    {sc.semantic_fit:.3f}")
    print(f"  behavioral mult     x{sc.behavioral.multiplier:.3f}"
          + (f"   notes: {', '.join(sc.behavioral.notes)}" if sc.behavioral.notes else ""))
    print(f"  base_fit            {sc.base_fit:.3f}")
    print(f"  FINAL SCORE         {sc.score:.4f}")
    print(f"  reasoning: {reason_mod.generate(sc, rank or 1)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="./sample_input.jsonl")
    ap.add_argument("--candidate", help="A specific CAND_XXXXXXX id to explain")
    ap.add_argument("--top", type=int, default=0, help="Explain the top-N instead")
    args = ap.parse_args(argv)

    cfg = DEFAULT_CONFIG
    raws = list(iter_candidates(args.candidates))
    feats = [feat_mod.extract_features(c, RELEASED_JD_PROFILE) for c in raws]
    ids = [f.candidate_id for f in feats]
    sem = SemanticScorer.build(ids, [f.semantic_doc for f in feats],
                               RELEASED_JD_PROFILE, use_dense=False)
    scored = []
    for c, f in zip(raws, feats):
        b = sig_mod.availability(c, cfg.behavioral)
        h = hp_mod.detect(c)
        scored.append(score_candidate(f, sem.score(f.candidate_id), b, h, cfg))

    if args.candidate:
        match = [s for s in scored if s.features.candidate_id == args.candidate]
        if not match:
            print(f"Candidate {args.candidate} not found in {args.candidates}", file=sys.stderr)
            return 1
        _explain(match[0])
    else:
        n = args.top or 5
        scored.sort(key=lambda s: (-s.score, s.features.candidate_id))
        for rank, sc in enumerate(scored[:n], start=1):
            _explain(sc, rank)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
