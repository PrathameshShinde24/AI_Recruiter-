"""I/O helpers: stream candidates from JSONL(.gz) and write a spec-valid CSV."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Iterator


def iter_candidates(path: str | Path) -> Iterator[dict]:
    """Yield candidate dicts from a .jsonl or .jsonl.gz file, one at a time.

    Streaming keeps peak memory well under the 16 GB budget even though the
    uncompressed pool is ~465 MB.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    mode = "rt"
    with opener(path, mode, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_candidates(path: str | Path) -> list[dict]:
    return list(iter_candidates(path))


def write_submission(rows: list[dict], out_path: str | Path) -> None:
    """Write the ranked rows as a UTF-8 CSV matching the required header exactly.

    `rows` must be ordered by rank and contain keys:
    candidate_id, rank, score, reasoning.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for r in rows:
            writer.writerow([
                r["candidate_id"],
                int(r["rank"]),
                f"{float(r['score']):.4f}",
                r["reasoning"],
            ])
