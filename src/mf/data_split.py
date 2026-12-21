"""Inductive cold-start 評価のための商品列 split ユーティリティ.

`data_split.parquet` を読み込み，学習時に test 列を観測マスクから除外し，
fit / val / test の 3-way 分割マスクを構築する．
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _resolve_index_col(df: pd.DataFrame) -> str:
    """インデックス列名 (item_index または book_index) を解決する."""
    if "item_index" in df.columns:
        return "item_index"
    if "book_index" in df.columns:
        return "book_index"
    raise ValueError(
        "split parquet に 'item_index' または 'book_index' 列がありません: "
        f"columns={df.columns.tolist()}"
    )


def load_split_indices(
    split_parquet: Path,
    n_items: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """商品列の train / test 分割インデックスを parquet から取得する.

    Args:
        split_parquet: `item_index` (または `book_index`) と `split` 列を持つ parquet
        n_items: 期待する商品数 (任意，指定時は parquet との整合性を確認)

    Returns:
        (train_indices, test_indices): いずれも昇順 1D int64 numpy 配列

    Raises:
        FileNotFoundError: parquet が存在しない場合
        ValueError: parquet のスキーマ不正，または n_items 不一致
    """
    if not split_parquet.exists():
        raise FileNotFoundError(
            f"split parquet が見つかりません: {split_parquet}. "
            "前処理スクリプトで生成してください．"
        )

    df = pd.read_parquet(split_parquet)
    idx_col = _resolve_index_col(df)
    if "split" not in df.columns:
        raise ValueError(
            f"split parquet に 'split' 列がありません: columns={df.columns.tolist()}"
        )

    if n_items is not None and len(df) != n_items:
        raise ValueError(
            f"split parquet の行数 {len(df)} と n_items={n_items} が不一致"
        )

    train_indices = np.sort(
        df.loc[df["split"] == "train", idx_col].to_numpy(dtype=np.int64, copy=True)
    )
    test_indices = np.sort(
        df.loc[df["split"] == "test", idx_col].to_numpy(dtype=np.int64, copy=True)
    )
    return train_indices, test_indices


def load_fold_indices(
    split_parquet: Path,
    n_items: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """3-way 分割 (fit / val / test) のインデックスを返す.

    `data_split.parquet` の `fold` 列 (fit / val / test) を読み込む．
    fit: 学習用，val: 学習中の早期終了用，test: 最終評価用．

    Args:
        split_parquet: `item_index` (または `book_index`), `split`, `fold` 列の parquet
        n_items: 期待する商品数 (任意)

    Returns:
        (fit_indices, val_indices, test_indices): いずれも昇順 int64 1D 配列
    """
    if not split_parquet.exists():
        raise FileNotFoundError(f"split parquet が見つかりません: {split_parquet}")

    df = pd.read_parquet(split_parquet)
    idx_col = _resolve_index_col(df)
    if "fold" not in df.columns:
        raise ValueError(
            f"split parquet に 'fold' 列がありません: columns={df.columns.tolist()}"
        )

    if n_items is not None and len(df) != n_items:
        raise ValueError(
            f"split parquet の行数 {len(df)} と n_items={n_items} が不一致"
        )

    fit_indices = np.sort(
        df.loc[df["fold"] == "fit", idx_col].to_numpy(dtype=np.int64, copy=True)
    )
    val_indices = np.sort(
        df.loc[df["fold"] == "val", idx_col].to_numpy(dtype=np.int64, copy=True)
    )
    test_indices = np.sort(
        df.loc[df["fold"] == "test", idx_col].to_numpy(dtype=np.int64, copy=True)
    )
    return fit_indices, val_indices, test_indices


def build_column_mask(
    mask: torch.Tensor,
    keep_indices: np.ndarray,
) -> torch.Tensor:
    """指定した列インデックスだけを残したマスクを返す (他列は False/0).

    Args:
        mask: 元の観測マスク (m, n)
        keep_indices: 残す列インデックス (1D)

    Returns:
        keep_indices 以外の列を False (bool) / 0 (float) にした新しいマスク
    """
    if mask.ndim != 2:
        raise ValueError(f"mask は 2D である必要があります: shape={tuple(mask.shape)}")

    out = torch.zeros_like(mask)
    idx = torch.as_tensor(keep_indices, dtype=torch.long, device=mask.device)
    out[:, idx] = mask[:, idx]
    return out


def apply_inductive_mask(
    mask: torch.Tensor,
    test_indices: np.ndarray,
) -> torch.Tensor:
    """観測マスクから test 列を除外した新しいマスクを返す.

    Args:
        mask: 観測マスク (m, n)，bool または float
        test_indices: test 商品のインデックス (1D)

    Returns:
        test 列を False/0 にした新しいマスク (元と同じ dtype, shape)
    """
    if mask.ndim != 2:
        raise ValueError(f"mask は 2D である必要があります: shape={tuple(mask.shape)}")

    mask_train = mask.clone()
    idx = torch.as_tensor(test_indices, dtype=torch.long, device=mask.device)
    mask_train[:, idx] = False if mask.dtype == torch.bool else 0
    return mask_train


def summarize_split(
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    n_items: int,
) -> dict[str, int]:
    """split 分布のサマリを辞書で返す (ログ用)."""
    return {
        "n_items_total": int(n_items),
        "n_train_items": int(len(train_indices)),
        "n_test_items": int(len(test_indices)),
    }
