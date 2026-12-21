"""モデル・データ分割モジュールの単体テスト."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.mf.ablation_models import NPMISphereModelFlex
from src.mf.baseline_content_concat import (
    ContentConcatConfig,
    ContentConcatModel,
    fit_content_concat,
)
from src.mf.baseline_dropoutnet import DropoutNetBaseline, DropoutNetConfig
from src.mf.data_split import build_column_mask, load_fold_indices, load_split_indices
from src.mf.model import NPMISphereModel


def test_npmi_sphere_model_unit_norm_and_inductive() -> None:
    """NPMISphereModel の出力埋め込みは単位 L2 ノルムを持ち勾配が流れる."""
    torch.manual_seed(0)
    m, n, p, q, k = 6, 15, 4, 5, 8
    X = torch.randn(m, p)
    B = torch.randn(n, q)
    R = torch.empty(m, n).uniform_(-1.0, 1.0)
    mask = torch.ones(m, n, dtype=torch.bool)

    model = NPMISphereModel(
        user_side_dim=p, item_side_dim=q, embedding_dim=k, mlp_hidden_dim=16
    )
    U, V = model(X, B)
    assert U.shape == (m, k)
    assert V.shape == (n, k)
    assert torch.allclose(U.norm(dim=1), torch.ones(m), atol=1e-5)
    assert torch.allclose(V.norm(dim=1), torch.ones(n), atol=1e-5)

    loss, details = model.compute_loss(R, X, B, mask)
    assert loss.item() >= 0.0
    assert "mf_loss" in details
    loss.backward()
    assert model.user_encoder.linear.weight.grad is not None

    # 未知商品の帰納的埋め込み生成
    model.eval()
    B_new = torch.randn(3, q)
    V_new = model.get_item_embeddings(B_new)
    assert V_new.shape == (3, k)
    assert torch.allclose(V_new.norm(dim=1), torch.ones(3), atol=1e-5)


def test_npmi_sphere_flex_without_norm_and_frobenius() -> None:
    """use_l2_norm=False のとき Frobenius 正則化項が損失に含まれる."""
    torch.manual_seed(1)
    m, n, p, q, k = 5, 12, 3, 4, 6
    X = torch.randn(m, p)
    B = torch.randn(n, q)
    R = torch.randn(m, n)
    mask = torch.ones(m, n, dtype=torch.bool)

    model = NPMISphereModelFlex(
        user_side_dim=p,
        item_side_dim=q,
        embedding_dim=k,
        mlp_hidden_dim=12,
        use_l2_norm=False,
        frobenius_lambda=0.01,
    )
    total_loss, details = model.compute_loss(R, X, B, mask)
    assert "frob_loss" in details
    assert total_loss.item() > details["mf_loss"].item()


def test_baselines_short_fit() -> None:
    """DropoutNet と ContentConcat が小データで正常に学習・推論できる."""
    torch.manual_seed(0)
    m, n, p, q = 4, 12, 3, 4
    X = torch.randn(m, p)
    B = torch.randn(n, q)
    R = torch.empty(m, n).uniform_(-0.5, 0.5)
    mask_fit = torch.zeros(m, n, dtype=torch.bool)
    mask_fit[:, :8] = True
    mask_val = torch.zeros(m, n, dtype=torch.bool)
    mask_val[:, 8:10] = True

    dn_cfg = DropoutNetConfig(
        embedding_dim=4,
        hidden_dim=8,
        epochs=5,
        warmup_epochs=2,
        early_stopping_patience=5,
        verbose=0,
    )
    dn = DropoutNetBaseline(m, n, p, q, dn_cfg)
    res_dn = dn.fit(R, mask_fit.float(), X, B, val_mask=mask_val.float())
    u, v = dn.extract_uv(X, B)
    assert u.shape == (m, 4) and v.shape == (n, 4)
    assert res_dn["restored_best_weights"] is True

    cc = ContentConcatModel(p, q, hidden_dims=(16, 8), dropout=0.0)
    cc_cfg = ContentConcatConfig(
        hidden_dims=(16, 8),
        epochs=3,
        batch_size=16,
        warmup_epochs=1,
        early_stopping_patience=5,
        verbose=0,
    )
    res_cc = fit_content_concat(
        cc, R, mask_fit, X, B, cc_cfg, device=torch.device("cpu"), val_mask=mask_val
    )
    scores = cc.predict_full(X, B)
    assert scores.shape == (m, n)
    assert res_cc["restored_best_weights"] is True


def test_data_split_3way_disjoint(tmp_path: Path) -> None:
    """fit / val / test の 3-fold マスクが互いに排他であることを検証する."""
    df = pd.DataFrame(
        {
            "book_index": np.arange(10),
            "split": ["train"] * 8 + ["test"] * 2,
            "fold": ["fit"] * 6 + ["val"] * 2 + ["test"] * 2,
        }
    )
    split_path = tmp_path / "split.parquet"
    df.to_parquet(split_path, index=False)

    train_idx, test_idx = load_split_indices(split_path, n_items=10)
    fit_idx, val_idx, test_fold_idx = load_fold_indices(split_path, n_items=10)
    assert len(train_idx) == 8 and len(test_idx) == 2
    assert np.array_equal(test_idx, test_fold_idx)

    mask = torch.ones((4, 10), dtype=torch.bool)
    m_fit = build_column_mask(mask, fit_idx)
    m_val = build_column_mask(mask, val_idx)
    m_test = build_column_mask(mask, test_fold_idx)
    assert not (m_fit & m_val).any()
    assert not (m_fit & m_test).any()
    assert not (m_val & m_test).any()
    assert torch.equal(m_fit | m_val | m_test, mask)
