#!/usr/bin/env python3
"""Optional offline pre-computation of dense candidate + JD-aspect embeddings.

This step MAY use the network (to download the sentence-transformer model) and
MAY exceed the 5-minute window -- that is allowed by the spec, because it runs
ahead of time. The ranking step (`rank.py`) then loads these artifacts and runs
fully offline within the budget.

    python precompute_embeddings.py --candidates ./candidates.jsonl

Artifacts written to ./artifacts:
    candidate_embeddings.npy   (N, D) float32, L2-normalisable
    candidate_ids.json         the candidate_id for each row, in order
    jd_aspects.npz             pos/neg aspect embeddings for the released JD

If sentence-transformers is unavailable, this script exits gracefully and the
ranker will simply use its TF-IDF backend.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from redrob_ranker import config  # noqa: E402
from redrob_ranker.features import build_semantic_doc  # noqa: E402
from redrob_ranker.jd import RELEASED_JD_PROFILE  # noqa: E402
from redrob_ranker.loading import iter_candidates  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="./candidates.jsonl")
    ap.add_argument("--model", default=config.EMBEDDING_MODEL_NAME)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="Embed only first N (debug)")
    args = ap.parse_args(argv)

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("sentence-transformers not installed; skipping. "
              "The ranker will use its TF-IDF backend.", file=sys.stderr)
        return 0

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading model {args.model} ...")
    model = SentenceTransformer(args.model)

    ids, docs = [], []
    for i, raw in enumerate(iter_candidates(args.candidates)):
        ids.append(raw["candidate_id"])
        docs.append(build_semantic_doc(raw))
        if args.limit and i + 1 >= args.limit:
            break
    print(f"Embedding {len(docs)} candidate documents ...")

    t0 = time.time()
    emb = model.encode(
        docs, batch_size=args.batch_size, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True,
    ).astype(np.float32)
    print(f"Embedded in {time.time()-t0:.1f}s; shape {emb.shape}")

    np.save(config.EMBEDDINGS_FILE, emb)
    config.EMBEDDING_IDS_FILE.write_text(json.dumps(ids), encoding="utf-8")

    pos = model.encode(RELEASED_JD_PROFILE.aspect_queries, convert_to_numpy=True,
                       normalize_embeddings=True).astype(np.float32)
    neg = model.encode(RELEASED_JD_PROFILE.negative_aspects, convert_to_numpy=True,
                       normalize_embeddings=True).astype(np.float32)
    np.savez(config.ARTIFACTS_DIR / "jd_aspects.npz", pos=pos, neg=neg)

    print(f"Wrote artifacts to {config.ARTIFACTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
