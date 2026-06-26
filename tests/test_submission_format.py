"""The produced CSV must satisfy the official validator's rules."""

import csv
import re

import factories as F
from redrob_ranker.loading import write_submission

CANDIDATE_ID_PATTERN = re.compile(r"^CAND_[0-9]{7}$")


def _make_rows(n=100):
    rows = []
    for i in range(n):
        rows.append({
            "candidate_id": f"CAND_{i:07d}",
            "rank": i + 1,
            "score": round(1.0 - i * 0.005, 4),
            "reasoning": f"Reasoning number {i} with specific facts.",
        })
    return rows


def test_written_csv_matches_validator_rules(tmp_path):
    out = tmp_path / "team_x.csv"
    write_submission(_make_rows(), out)

    with open(out, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        data = [r for r in reader if any(c.strip() for c in r)]

    assert header == ["candidate_id", "rank", "score", "reasoning"]
    assert len(data) == 100

    ranks, scores, ids = [], [], set()
    for row in data:
        cid, rank, score, _ = row
        assert CANDIDATE_ID_PATTERN.match(cid)
        assert cid not in ids
        ids.add(cid)
        ranks.append(int(rank))
        scores.append(float(score))
    assert sorted(ranks) == list(range(1, 101))
    # Non-increasing scores.
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))


def test_pipeline_end_to_end_small(tmp_path):
    """A tiny end-to-end run produces a valid, monotonic ranking."""
    import json

    from redrob_ranker.pipeline import rank_candidates

    cands = [F.strong_fit(), F.keyword_stuffer(), F.honeypot(), F.unavailable_ghost()]
    src = tmp_path / "c.jsonl"
    src.write_text("\n".join(json.dumps(c) for c in cands), encoding="utf-8")

    rows = rank_candidates(src, verbose=False)
    assert len(rows) == 4
    assert rows[0]["candidate_id"] == "CAND_0000001"   # strong fit ranks first
    assert rows[-1]["candidate_id"] == "CAND_0000003"  # honeypot ranks last
    scores = [r["score"] for r in rows]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
