"""Semantic relevance: contextual fit beyond keywords.

Two interchangeable backends, chosen automatically:

* **Dense** -- if precomputed candidate embeddings exist in `artifacts/`, we use
  them with precomputed JD-aspect embeddings (cosine similarity). This is the
  highest-quality path and is fully offline at ranking time (no model download,
  no network) because everything was embedded ahead of time.

* **TF-IDF** -- if no artifacts are present, we fall back to a pure-scikit-learn
  TF-IDF vector space fitted on the candidate pool. No downloads, no network,
  comfortably inside the 5-minute budget. Lexical rather than dense, but the
  structured role/career/skill components carry the trap-avoidance regardless.

Either way we return, per candidate, a semantic_fit in [0, 1] that rewards
matching the JD's positive aspects and is dampened by matching its anti-fit
("non-technical / pure-wrapper") narrative.
"""

from __future__ import annotations

import json

import numpy as np

from . import config


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _scale_pool(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Combine positive aspect sim and anti-fit sim into a pool-normalised score."""
    raw = pos - 0.5 * neg
    raw = np.clip(raw, 0.0, None)
    p99 = np.percentile(raw, 99) if raw.size else 1.0
    if p99 <= 1e-9:
        p99 = raw.max() if raw.size and raw.max() > 0 else 1.0
    return np.clip(raw / p99, 0.0, 1.0)


class SemanticScorer:
    """Computes semantic_fit for an ordered list of candidates."""

    def __init__(self, backend: str, scores_by_id: dict[str, float]):
        self.backend = backend
        self._scores = scores_by_id

    def score(self, candidate_id: str) -> float:
        return self._scores.get(candidate_id, 0.0)

    # ---- constructors --------------------------------------------------
    @classmethod
    def build(cls, candidate_ids: list[str], docs: list[str], profile,
              use_dense: bool = True) -> "SemanticScorer":
        if use_dense and config.EMBEDDINGS_FILE.exists() and config.EMBEDDING_IDS_FILE.exists():
            try:
                return cls._build_dense(candidate_ids, profile)
            except Exception as exc:  # noqa: BLE001 - dense is best-effort
                print(f"[semantic] dense backend unavailable ({exc}); using TF-IDF.")
        return cls._build_tfidf(candidate_ids, docs, profile)

    @classmethod
    def _build_dense(cls, candidate_ids, profile) -> "SemanticScorer":
        emb = np.load(config.EMBEDDINGS_FILE).astype(np.float32)
        ids = json.loads(config.EMBEDDING_IDS_FILE.read_text(encoding="utf-8"))
        id_to_row = {cid: i for i, cid in enumerate(ids)}

        aspects_path = config.ARTIFACTS_DIR / "jd_aspects.npz"
        if not aspects_path.exists():
            raise FileNotFoundError("jd_aspects.npz missing")
        az = np.load(aspects_path)
        pos_q = _normalize_rows(az["pos"].astype(np.float32))
        neg_q = _normalize_rows(az["neg"].astype(np.float32))

        emb_n = _normalize_rows(emb)
        # pos sim: mean of top-2 aspect similarities per candidate.
        pos_sim_all = emb_n @ pos_q.T                      # (N, P)
        topk = np.sort(pos_sim_all, axis=1)[:, -2:]
        pos = topk.mean(axis=1)
        neg = (emb_n @ neg_q.T).max(axis=1)

        scaled = _scale_pool(pos, neg)
        scores = {}
        for cid in candidate_ids:
            row = id_to_row.get(cid)
            scores[cid] = float(scaled[row]) if row is not None else 0.0
        print(f"[semantic] dense backend: {emb.shape[0]} embeddings, dim {emb.shape[1]}.")
        return cls("dense", scores)

    @classmethod
    def _build_tfidf(cls, candidate_ids, docs, profile) -> "SemanticScorer":
        # HashingVectorizer needs no vocabulary fit (stateless, single pass) and
        # is markedly faster than TfidfVectorizer on a 100K-doc corpus; we layer
        # IDF on top via TfidfTransformer. Both are pure scikit-learn (offline).
        from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

        pos_aspects = profile.aspect_queries
        neg_aspects = profile.negative_aspects
        hv = HashingVectorizer(
            ngram_range=(1, 2), n_features=2 ** 20, alternate_sign=False,
            norm=None, stop_words="english",
        )
        counts = hv.transform(docs)                        # (N, F) sparse counts
        tfidf = TfidfTransformer(sublinear_tf=True)
        doc_mat = tfidf.fit_transform(counts)              # L2-normalised
        q_mat = tfidf.transform(hv.transform(pos_aspects + neg_aspects))
        n_pos = len(pos_aspects)

        sims = (doc_mat @ q_mat.T).toarray()               # (N, P+Q)
        pos_sim_all, neg_sim_all = sims[:, :n_pos], sims[:, n_pos:]
        if pos_sim_all.shape[1] >= 2:
            pos = np.sort(pos_sim_all, axis=1)[:, -2:].mean(axis=1)
        else:
            pos = pos_sim_all.max(axis=1)
        neg = neg_sim_all.max(axis=1) if neg_sim_all.shape[1] else np.zeros(len(docs))

        scaled = _scale_pool(pos, neg)
        scores = {cid: float(scaled[i]) for i, cid in enumerate(candidate_ids)}
        print(f"[semantic] TF-IDF (hashing) backend: {doc_mat.shape[0]} docs.")
        return cls("tfidf", scores)
