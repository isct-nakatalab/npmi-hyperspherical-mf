"""PMI / NPMI ユーティリティの単体テスト."""

from __future__ import annotations

import torch

from src.utils.pmi import compute_npmi, compute_pmi, npmi_to_R


def test_compute_npmi_independent_matrix_is_zero() -> None:
    """行と列が独立な購買行列の NPMI は 0 になる."""
    row_factor = torch.tensor([[10.0], [20.0], [30.0]])
    col_factor = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    R = row_factor @ col_factor
    npmi, mask = compute_npmi(R)
    assert mask.all()
    assert torch.allclose(npmi, torch.zeros_like(npmi), atol=1e-5)


def test_compute_npmi_range_and_mask() -> None:
    """NPMI は [-1, 1] に収まり，未観測エントリは 0 になる."""
    R = torch.tensor(
        [
            [50.0, 0.0, 5.0, 1.0],
            [1.0, 40.0, 0.0, 10.0],
            [0.0, 5.0, 60.0, 2.0],
        ],
        dtype=torch.float32,
    )
    npmi, mask = compute_npmi(R)
    assert torch.equal(mask, R > 0)
    assert float(npmi.min()) >= -1.0
    assert float(npmi.max()) <= 1.0
    assert torch.all(npmi[~mask] == 0.0)


def test_compute_pmi_and_inverse() -> None:
    """PMI が計算でき，npmi_to_R が観測値を概ね復元する."""
    R = torch.tensor(
        [[10.0, 20.0, 5.0], [30.0, 10.0, 15.0]],
        dtype=torch.float32,
    )
    pmi, mask = compute_pmi(R)
    assert mask.all()
    assert torch.isfinite(pmi).all()

    npmi, _ = compute_npmi(R)
    R_rec = npmi_to_R(
        npmi,
        row_sum=R.sum(dim=1, keepdim=True),
        col_sum=R.sum(dim=0, keepdim=True),
        total_sum=float(R.sum().item()),
    )
    assert torch.allclose(R_rec, R, rtol=1e-3, atol=1e-3)
