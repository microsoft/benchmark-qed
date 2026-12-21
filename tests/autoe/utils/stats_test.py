# Copyright (c) 2025 Microsoft Corporation.
"""Tests for the clustered permutation test p-value."""

import pytest

from benchmark_qed.autoe.utils.stats import (
    combine_pvalues,
    run_clustered_permutation_test,
)


def _one_sided_clusters(n_questions: int, n_assertions: int = 3):
    # Method A passes every assertion and method B fails every assertion, so
    # no label permutation can produce a larger difference than observed.
    groups = {
        "A": [1.0] * (n_questions * n_assertions),
        "B": [0.0] * (n_questions * n_assertions),
    }
    clusters = [f"q{i}" for i in range(n_questions) for _ in range(n_assertions)]
    return groups, {"A": clusters, "B": clusters}


def test_two_group_p_value_is_never_zero():
    groups, cluster_ids = _one_sided_clusters(30)

    result = run_clustered_permutation_test(
        groups, cluster_ids, n_permutations=200, seed=0
    )

    assert result.omnibus.p_value == pytest.approx(1 / 201)
    assert result.omnibus.is_significant


def test_multi_group_p_value_is_never_zero():
    groups, cluster_ids = _one_sided_clusters(30)
    groups["C"] = [0.5] * len(groups["A"])
    cluster_ids["C"] = cluster_ids["A"]

    result = run_clustered_permutation_test(
        groups, cluster_ids, n_permutations=200, seed=0
    )

    assert result.omnibus.p_value > 0
    assert result.omnibus.p_value >= 1 / 201


def test_permutation_p_value_can_be_combined_across_datasets():
    groups, cluster_ids = _one_sided_clusters(30)
    p = run_clustered_permutation_test(
        groups, cluster_ids, n_permutations=200, seed=0
    ).omnibus.p_value

    combined = combine_pvalues([p, 0.03])

    assert 0 < combined.combined_p_value < 0.05


def test_no_difference_gives_p_value_one():
    groups = {"A": [0.5] * 12, "B": [0.5] * 12}
    clusters = [f"q{i}" for i in range(4) for _ in range(3)]

    result = run_clustered_permutation_test(
        groups, {"A": clusters, "B": clusters}, n_permutations=100, seed=0
    )

    assert result.omnibus.p_value == pytest.approx(1.0)
