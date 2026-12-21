"""PMI / NPMI 計算ユーティリティ.

購買行列 (店舗 x 商品) から PMI (Pointwise Mutual Information) および
NPMI (Normalized PMI) を計算する．
"""

from __future__ import annotations

import torch


def compute_pmi(R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """購買行列から PMI 行列を計算する.

    PMI(i, j) = log(p(i, j) / (p(i) * p(j)))
              = log((R(i, j) * N) / (row_sum(i) * col_sum(j)))

    Args:
        R: 購買行列 (店舗数 x 商品数)

    Returns:
        pmi: PMI 行列 (店舗数 x 商品数)
        mask: 有効エントリのマスク (店舗数 x 商品数)
    """
    row_sum = R.sum(dim=1, keepdim=True)
    col_sum = R.sum(dim=0, keepdim=True)
    total_sum = R.sum()
    mask = R > 0
    denom = torch.clamp(row_sum * col_sum, min=1e-12)
    ratio = torch.where(mask, (R * total_sum) / denom, torch.ones_like(R))
    pmi = torch.where(
        mask,
        torch.log(ratio),
        torch.zeros_like(R, dtype=torch.float32),
    )
    return pmi, mask


def compute_npmi(R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """購買行列から NPMI 行列を計算する.

    NPMI(i, j) = PMI(i, j) / (-log(p(i, j)))
               = PMI(i, j) / (log(N) - log(R(i, j)))

    値域は [-1, 1] に正規化される:
    - NPMI = 1: 完全な共起 (p(i, j) = p(i) = p(j))
    - NPMI = 0: 独立 (p(i, j) = p(i) * p(j))
    - NPMI = -1: 完全な排他 (共起しない)

    Args:
        R: 購買行列 (店舗数 x 商品数)

    Returns:
        npmi: NPMI 行列 (店舗数 x 商品数)，値域 [-1, 1]
        mask: 有効エントリのマスク (店舗数 x 商品数)
    """
    row_sum = R.sum(dim=1, keepdim=True)
    col_sum = R.sum(dim=0, keepdim=True)
    total_sum = R.sum()
    mask = R > 0

    log_R = torch.log(torch.where(mask, R, torch.ones_like(R)))
    log_N = torch.log(torch.clamp(total_sum, min=1e-12))
    log_row = torch.log(torch.clamp(row_sum, min=1e-12))
    log_col = torch.log(torch.clamp(col_sum, min=1e-12))

    pmi = log_R + log_N - log_row - log_col
    h = log_N - log_R

    eps = 1e-10
    npmi = torch.where(
        mask & (h > eps),
        pmi / torch.where(h > eps, h, torch.ones_like(h)),
        torch.zeros_like(R, dtype=torch.float32),
    )

    npmi = torch.clamp(npmi, -1.0, 1.0)
    return npmi, mask


def npmi_to_R(
    npmi: torch.Tensor,
    row_sum: torch.Tensor,
    col_sum: torch.Tensor,
    total_sum: float,
) -> torch.Tensor:
    """NPMI 行列から購買行列 R を逆算する.

    Args:
        npmi: NPMI 行列 (店舗数 x 商品数)，値域 [-1, 1]
        row_sum: 店舗ごとの販売数量の合計 (店舗数, 1)
        col_sum: 商品ごとの販売数量の合計 (1, 商品数)
        total_sum: 全体の販売数量の合計

    Returns:
        R: 逆算された購買行列 (店舗数 x 商品数)
    """
    log_N = torch.log(torch.tensor(total_sum, dtype=npmi.dtype, device=npmi.device))
    log_row = torch.log(torch.clamp(row_sum, min=1e-12))
    log_col = torch.log(torch.clamp(col_sum, min=1e-12))

    eps = 1e-6
    npmi_safe = torch.clamp(npmi, -1.0 + eps, 1.0)

    log_R = ((npmi_safe - 1) * log_N + log_row + log_col) / (1 + npmi_safe)
    R = torch.exp(log_R)
    R = torch.clamp(R, 0.0, total_sum)
    return R
