#!/usr/bin/env python3
"""Redrob Intelligent Candidate Ranker -- single-command entrypoint.

Produces the top-100 submission CSV from a candidate pool, fully offline and
within the challenge compute budget (<=5 min, <=16 GB RAM, CPU only, no network).

    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

If precomputed dense embeddings exist in ./artifacts they are used automatically;
otherwise the ranker falls back to an offline TF-IDF semantic backend. Either way
the ranking step makes no network calls.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make `src` importable when run from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from redrob_ranker.config import DEFAULT_CONFIG, Config  # noqa: E402
from redrob_ranker.loading import write_submission  # noqa: E402
from redrob_ranker.pipeline import rank_candidates  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Rank candidates for the released JD.")
    ap.add_argument("--candidates", default="./candidates.jsonl",
                    help="Path to candidates .jsonl or .jsonl.gz")
    ap.add_argument("--out", default="./submission.csv",
                    help="Output CSV path")
    ap.add_argument("--no-dense", action="store_true",
                    help="Force the offline TF-IDF backend even if embeddings exist")
    ap.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = ap.parse_args(argv)

    cand_path = Path(args.candidates)
    if not cand_path.exists():
        print(f"ERROR: candidates file not found: {cand_path}", file=sys.stderr)
        return 2

    cfg: Config = DEFAULT_CONFIG
    if args.no_dense:
        cfg = Config(use_dense_embeddings=False)

    t0 = time.time()
    rows = rank_candidates(cand_path, cfg=cfg, verbose=not args.quiet)
    write_submission(rows, args.out)
    if not args.quiet:
        print(f"[rank] wrote {len(rows)} rows to {args.out} "
              f"in {time.time()-t0:.1f}s total.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
