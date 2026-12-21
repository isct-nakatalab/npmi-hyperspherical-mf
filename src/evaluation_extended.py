"""拡張評価指標の純関数モジュール.

提供する指標:
- 人気バイアス定量化: ARP, APLT, ACLT, Gini
- ロングテール精度: head/tail-sliced NDCG@K, PS-Recall@K (beta sweep)
- BQS (Balanced Quality Score)
- Personalization (1 - 平均 Jaccard)
- 店舗内 Spearman 相関 (rho_store)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def _top_k_indices(
    scores: np.ndarray,
    k: int,
    tie_break_seed: int | None = None,
) -> np.ndarray:
    """各行について top-K のインデックスを降順で返す.

    Args:
        scores: shape (m, n)
        k: top-K
        tie_break_seed: 同値スコアのタイブレーク用シード (None なら決定論的)

    Returns:
        shape (m, k) の index 配列 (スコア降順)
    """
    m, n = scores.shape
    k = min(k, n)
    if tie_break_seed is not None:
        tie_key = np.random.default_rng(tie_break_seed).random(scores.shape)
        out = np.empty((m, k), dtype=np.int64)
        for i in range(m):
            out[i] = np.lexsort((tie_key[i], -scores[i]))[:k]
        return out

    partitioned = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(m)[:, None]
    top_scores = scores[rows, partitioned]
    order = np.argsort(-top_scores, axis=1)
    return partitioned[rows, order]


def _dcg(relevances: np.ndarray) -> np.ndarray:
    """DCG (行ごと)."""
    if relevances.size == 0:
        return np.zeros(relevances.shape[0], dtype=np.float64)
    discounts = np.log2(np.arange(relevances.shape[1]) + 2)
    return (relevances / discounts).sum(axis=1)


def arp(top_k_lists: np.ndarray, popularity: np.ndarray) -> float:
    """Average Recommendation Popularity (低いほど人気偏りが小さい)."""
    if top_k_lists.size == 0:
        return 0.0
    return float(popularity[top_k_lists].mean())


def aplt(top_k_lists: np.ndarray, tail_mask: np.ndarray) -> float:
    """Average % Long-Tail (高いほどロングテール商品を推薦)."""
    if top_k_lists.size == 0:
        return 0.0
    tail_in_top = tail_mask[top_k_lists]
    per_user = tail_in_top.mean(axis=1)
    return float(per_user.mean())


def aclt(top_k_lists: np.ndarray, tail_mask: np.ndarray) -> float:
    """Average Coverage Long-Tail."""
    if top_k_lists.size == 0:
        return 0.0
    m = top_k_lists.shape[0]
    tail_count = tail_mask[top_k_lists].sum()
    return float(tail_count) / float(m)


def recommendation_gini(top_k_lists: np.ndarray, n_items: int) -> float:
    """全アイテムの推薦頻度の Gini 係数 (低いほど均等)."""
    if top_k_lists.size == 0 or n_items == 0:
        return 0.0
    counts = np.bincount(top_k_lists.ravel(), minlength=n_items).astype(np.float64)
    if counts.sum() == 0:
        return 0.0
    sorted_counts = np.sort(counts)
    n = sorted_counts.size
    cum = np.cumsum(sorted_counts)
    indices = np.arange(1, n + 1)
    gini = (np.sum((2 * indices - n - 1) * sorted_counts)) / (n * cum[-1])
    return float(gini)


def _top_k_hit_matrix(
    preds: np.ndarray,
    targets: np.ndarray,
    k: int,
    tie_break_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """top-K の hit マスクと item インデックスを返す."""
    top_idx = _top_k_indices(preds, k, tie_break_seed=tie_break_seed)
    rows = np.arange(preds.shape[0])[:, None]
    hit_mask = targets[rows, top_idx]
    return hit_mask.astype(np.float64), top_idx


def ps_recall_at_k(
    preds: np.ndarray,
    targets: np.ndarray,
    popularity: np.ndarray,
    beta: float,
    k: int,
    *,
    popularity_floor: float = 1.0,
    tie_break_seed: int | None = None,
) -> float:
    """Popularity-Stratified Recall@K (Steck 2011)."""
    phi = np.maximum(popularity.astype(np.float64), popularity_floor)
    weights = np.ones_like(phi) if beta == 0.0 else np.power(phi, -float(beta))

    hit_mask, top_idx = _top_k_hit_matrix(
        preds, targets, k, tie_break_seed=tie_break_seed
    )
    numer = (hit_mask * weights[top_idx]).sum()
    denom = float((targets * weights[None, :]).sum())
    if denom == 0.0:
        return 0.0
    return float(numer / denom)


def ps_recall_sweep(
    preds: np.ndarray,
    targets: np.ndarray,
    popularity: np.ndarray,
    k: int,
    betas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    *,
    popularity_floor: float = 1.0,
    tie_break_seed: int | None = None,
) -> dict[float, float]:
    """複数 beta に対して PS-Recall@K を一括計算する."""
    phi = np.maximum(popularity.astype(np.float64), popularity_floor)
    hit_mask, top_idx = _top_k_hit_matrix(
        preds, targets, k, tie_break_seed=tie_break_seed
    )
    result: dict[float, float] = {}
    for beta in betas:
        weights = np.ones_like(phi) if beta == 0.0 else np.power(phi, -float(beta))
        numer = float((hit_mask * weights[top_idx]).sum())
        denom = float((targets * weights[None, :]).sum())
        result[float(beta)] = numer / denom if denom > 0 else 0.0
    return result


def head_tail_sliced_ndcg(
    preds: np.ndarray,
    targets: np.ndarray,
    head_mask: np.ndarray,
    tail_mask: np.ndarray,
    k: int,
    *,
    tie_break_seed: int | None = None,
) -> dict[str, float]:
    """head / tail それぞれに限定して NDCG@K を計算する."""
    results: dict[str, float] = {}
    for name, mask in (("head_ndcg", head_mask), ("tail_ndcg", tail_mask)):
        masked = np.where(mask[None, :], preds, -np.inf)
        top_idx = _top_k_indices(masked, k, tie_break_seed=tie_break_seed)
        rows = np.arange(preds.shape[0])[:, None]
        relevances = targets[rows, top_idx].astype(np.float64)

        gt_masked = targets * mask[None, :]
        ideal_sorted = -np.sort(-gt_masked, axis=1)[:, :k]
        dcg = _dcg(relevances)
        idcg = _dcg(ideal_sorted.astype(np.float64))
        valid = idcg > 0
        ndcg = np.zeros_like(dcg)
        ndcg[valid] = dcg[valid] / idcg[valid]
        results[name] = float(ndcg[valid].mean()) if valid.any() else 0.0
    return results


def bqs(
    preds: np.ndarray,
    targets: np.ndarray,
    popularity: np.ndarray,
    baseline_preds: np.ndarray,
    k: int = 10,
    bins: int = 3,
    *,
    epsilon: float = 1e-9,
) -> float:
    """Balanced Quality Score (Carraro & Bridge 2024)."""
    quantiles = np.quantile(popularity, np.linspace(0, 1, bins + 1)[1:-1])
    item_bin = np.digitize(popularity, quantiles)

    def _recall_per_bin(p: np.ndarray) -> dict[int, float]:
        hit_mask, top_idx = _top_k_hit_matrix(p, targets, k)
        by_bin: dict[int, float] = {}
        for b in range(bins):
            mask_item = item_bin == b
            top_bin = mask_item[top_idx]
            numer = float((hit_mask * top_bin).sum())
            denom = float((targets * mask_item[None, :]).sum())
            by_bin[b] = numer / denom if denom > 0 else 0.0
        return by_bin

    r_full = _recall_per_bin(preds)
    r_base = _recall_per_bin(baseline_preds)
    delta_low = r_full[0] - r_base[0]
    delta_high = r_full[bins - 1] - r_base[bins - 1]

    hit_all, _ = _top_k_hit_matrix(preds, targets, k)
    n_relevant_total = float(targets.sum())
    recall_global = (
        float(hit_all.sum() / n_relevant_total) if n_relevant_total > 0 else 0.0
    )

    balance = (delta_low - delta_high) / (abs(delta_low) + abs(delta_high) + epsilon)
    score = 0.5 * (1.0 + balance) * recall_global
    return float(score)


def personalization(top_k_lists: np.ndarray) -> float:
    """店舗間の推薦リスト Jaccard 非類似度の平均 (1 - 平均 Jaccard)."""
    m, k = top_k_lists.shape
    if m < 2 or k == 0:
        return 0.0
    jaccards: list[float] = []
    sets = [set(row.tolist()) for row in top_k_lists]
    for i in range(m):
        for j in range(i + 1, m):
            a, b = sets[i], sets[j]
            if not a and not b:
                continue
            union = len(a | b)
            if union == 0:
                continue
            jaccards.append(len(a & b) / union)
    if not jaccards:
        return 0.0
    return 1.0 - float(np.mean(jaccards))


def spearman_rho_store(
    scores: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
) -> float:
    """観測エントリにおける店舗内 Spearman 順位相関の店舗平均 (rho_store).

    予測または正解が定数となる店舗 (StoreMean 等) は相関が定義できないため
    スキップし，全店舗で定義不可の場合は NaN を返す．
    """
    values: list[float] = []
    for i in range(scores.shape[0]):
        keep = mask[i].astype(bool)
        if int(keep.sum()) < 2:
            continue
        rank_pred = rankdata(scores[i][keep])
        rank_truth = rankdata(truth[i][keep])
        if rank_pred.std() == 0.0 or rank_truth.std() == 0.0:
            continue
        values.append(float(np.corrcoef(rank_pred, rank_truth)[0, 1]))
    if not values:
        return float("nan")
    return float(np.mean(values))


def build_head_tail_masks(
    popularity: np.ndarray,
    head_ratio: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, float]:
    """人気度降順で上位 `head_ratio` を head，残りを tail とするマスクを返す."""
    n = popularity.size
    sorted_idx = np.argsort(-popularity)
    n_head = max(1, int(round(n * head_ratio)))
    head_idx = sorted_idx[:n_head]
    head_mask = np.zeros(n, dtype=bool)
    head_mask[head_idx] = True
    tail_mask = ~head_mask
    threshold = float(popularity[head_idx[-1]])
    return head_mask, tail_mask, threshold
