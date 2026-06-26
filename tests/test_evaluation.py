"""Unit tests for the ranking metrics against hand-computed values."""

import math

from redrob_ranker.evaluation import (
    average_precision, evaluate, ndcg_at_k, precision_at_k, reciprocal_rank,
)

REL = {"a": 4, "b": 3, "c": 2, "d": 0}


def test_perfect_ranking_ndcg_is_one():
    assert ndcg_at_k(["a", "b", "c", "d"], REL, 4) == 1.0


def test_reversed_ranking_ndcg_below_one():
    assert ndcg_at_k(["d", "c", "b", "a"], REL, 4) < 1.0


def test_ndcg_matches_manual_computation():
    # ranked [b, a]: gains 3,4 -> dcg = (2^3-1)/log2(2) + (2^4-1)/log2(3)
    ranked = ["b", "a", "c", "d"]
    dcg = (2 ** 3 - 1) / math.log2(2) + (2 ** 4 - 1) / math.log2(3) + \
          (2 ** 2 - 1) / math.log2(4) + 0
    idcg = (2 ** 4 - 1) / math.log2(2) + (2 ** 3 - 1) / math.log2(3) + \
           (2 ** 2 - 1) / math.log2(4) + 0
    assert abs(ndcg_at_k(ranked, REL, 4) - dcg / idcg) < 1e-9


def test_average_precision_binary():
    # relevant (tier>=3) = {a, b}. ranked [a, c, b, d]: hits at 1 and 3.
    ap = (1 / 1 + 2 / 3) / 2
    assert abs(average_precision(["a", "c", "b", "d"], REL) - ap) < 1e-9


def test_precision_at_k():
    assert precision_at_k(["a", "b", "c", "d"], REL, 2) == 1.0   # a,b both relevant
    assert precision_at_k(["c", "d", "a", "b"], REL, 2) == 0.0   # c,d not relevant


def test_reciprocal_rank():
    assert reciprocal_rank(["d", "c", "a", "b"], REL) == 1 / 3   # first relevant at pos 3


def test_composite_weights_sum_into_expected_range():
    res = evaluate(["a", "b", "c", "d"], REL)
    assert 0.0 <= res.composite <= 1.0
    assert res.ndcg_10 == 1.0
