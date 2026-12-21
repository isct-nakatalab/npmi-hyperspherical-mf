"""拡張評価指標および統一評価パイプラインの単体・結合テスト."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.eval_unified import evaluate_checkpoint, save_metrics_csv
from src.evaluation_extended import (
    _top_k_indices,
    aclt,
    aplt,
    arp,
    bqs,
    build_head_tail_masks,
    head_tail_sliced_ndcg,
    personalization,
    ps_recall_at_k,
    ps_recall_sweep,
    recommendation_gini,
    spearman_rho_store,
)


@pytest.fixture
def toy_case() -> dict[str, np.ndarray]:
    """3 店舗 x 10 商品の決定論的ケース."""
    m, n = 3, 10
    preds = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        preds[i] = np.arange(n) + i
    targets = np.zeros((m, n), dtype=np.float64)
    targets[0, [9, 8]] = 1.0
    targets[1, [7, 8]] = 1.0
    targets[2, [9, 7]] = 1.0
    popularity = np.linspace(100.0, 10.0, n)
    return {"preds": preds, "targets": targets, "popularity": popularity}


def test_ps_recall_beta0_equals_recall(toy_case: dict[str, np.ndarray]) -> None:
    """beta=0 の PS-Recall は通常 Recall@K と一致する."""
    preds = toy_case["preds"]
    targets = toy_case["targets"]
    popularity = toy_case["popularity"]

    assert abs(ps_recall_at_k(preds, targets, popularity, beta=0.0, k=5) - 1.0) < 1e-10
    assert (
        abs(ps_recall_at_k(preds, targets, popularity, beta=0.0, k=2) - (4.0 / 6.0))
        < 1e-10
    )


def test_ps_recall_sweep_consistency(toy_case: dict[str, np.ndarray]) -> None:
    """sweep の結果が個別呼び出しと一致する."""
    preds = toy_case["preds"]
    targets = toy_case["targets"]
    popularity = toy_case["popularity"]

    betas = (0.0, 0.5, 1.0)
    sweep_res = ps_recall_sweep(preds, targets, popularity, k=3, betas=betas)
    for beta in betas:
        single = ps_recall_at_k(preds, targets, popularity, beta=beta, k=3)
        assert abs(sweep_res[beta] - single) < 1e-10


def test_popularity_bias_metrics(toy_case: dict[str, np.ndarray]) -> None:
    """ARP / APLT / ACLT / Gini / head-tail NDCG の手計算検証."""
    preds = toy_case["preds"]
    targets = toy_case["targets"]
    popularity = toy_case["popularity"]

    head_mask, tail_mask, _ = build_head_tail_masks(popularity, head_ratio=0.2)
    top = _top_k_indices(preds, 3)

    assert abs(arp(top, popularity) - popularity[[9, 8, 7]].mean()) < 1e-10
    assert abs(aplt(top, tail_mask) - 1.0) < 1e-10
    assert abs(aclt(top, tail_mask) - 3.0) < 1e-10

    uniform_lists = np.arange(5).reshape(1, 5).repeat(5, axis=0)
    assert recommendation_gini(uniform_lists, 5) < 1e-9

    ht = head_tail_sliced_ndcg(preds, targets, head_mask, tail_mask, k=3)
    assert ht["head_ndcg"] == 0.0
    assert 0.0 < ht["tail_ndcg"] <= 1.0


def test_personalization_and_bqs() -> None:
    """Personalization と BQS の境界ケース検証."""
    same = np.tile(np.array([0, 1, 2]), (3, 1))
    disjoint = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    assert abs(personalization(same)) < 1e-10
    assert abs(personalization(disjoint) - 1.0) < 1e-10

    rng = np.random.default_rng(0)
    preds = rng.random((3, 9))
    targets = np.zeros((3, 9), dtype=np.float64)
    targets[:, [0, 4, 8]] = 1.0
    popularity = np.arange(9, dtype=np.float64) + 1.0
    score = bqs(preds, targets, popularity, baseline_preds=preds, k=3)
    hit_all = targets[np.arange(3)[:, None], _top_k_indices(preds, 3)].sum()
    recall_global = hit_all / targets.sum()
    assert abs(score - 0.5 * recall_global) < 1e-9


def test_spearman_rho_store_and_unified_csv(tmp_path: Path) -> None:
    """rho_store と eval_unified の CSV 出力が一貫して動作する."""
    m, n = 4, 10
    truth = np.tile(np.linspace(-0.5, 0.5, n), (m, 1)).astype(np.float32)
    mask = np.ones((m, n), dtype=bool)
    assert abs(spearman_rho_store(truth, truth, mask) - 1.0) < 1e-9
    assert np.isnan(spearman_rho_store(np.ones_like(truth), truth, mask))

    u = torch.randn(m, 4)
    v = torch.randn(n, 4)
    r_npmi = torch.from_numpy(truth)
    mask_t = torch.from_numpy(mask)
    pop = np.linspace(100.0, 10.0, n)

    ranking, recon_tr, recon_te, pop_m = evaluate_checkpoint(
        u,
        v,
        r_npmi,
        mask_t,
        train_indices=np.arange(0, 6),
        test_indices=np.arange(6, 10),
        k_values=(2, 4),
        popularity=pop,
    )
    out_csv = tmp_path / "metrics.csv"
    save_metrics_csv(
        ranking,
        recon_tr,
        recon_te,
        out_csv,
        condition="Full",
        seed=0,
        pop_metrics=pop_m,
    )
    df = pd.read_csv(out_csv)
    assert len(df) == 2
    for col in (
        "precision",
        "recall",
        "map",
        "ndcg",
        "personalization",
        "aplt",
        "arp",
        "head_ndcg",
        "tail_ndcg",
        "ps_recall_b050",
        "r2_test",
        "rho_store_test",
    ):
        assert col in df.columns
