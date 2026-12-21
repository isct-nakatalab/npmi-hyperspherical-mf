"""M5 Walmart データセットの前処理スクリプト.

Kaggle の M5 Forecasting - Accuracy の生データ
(`sales_train_evaluation.csv`, `sell_prices.csv`) から，
本リポジトリの学習・評価に必要な行列ファイル群および商品分割ファイルを生成する．

リーク防止仕様 (論文 camera-ready 準拠):
- 商品列を fit / val / test の 3-fold (64% / 16% / 20%) に分割する．
- 店舗特徴量 `X.csv` の部門・カテゴリ別販売シェア 10 次元は train 列 (fit + val)
  の商品のみから計算する．
- `npmi_matrix.pt` の周辺和と同時確率は列の用途ごとに分離して計算する:
  - fit 列: fit 列のみの販売数から算出
  - val 列: fit + val 列の販売数から算出
  - test 列: 全列の販売数から算出 (評価の正解)

使用例:
    uv run python scripts/preprocess_m5.py \\
        --raw-dir data/m5/raw \\
        --out-dir data/m5/processed \\
        --split-parquet data/m5/data_split.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.pmi import compute_npmi  # noqa: E402

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)

TAU = 5
DATA_SPLIT_SEED = 42
VAL_SEED = 42
TEST_RATIO = 0.20
VAL_RATIO_OF_TRAIN = 0.20


def make_split_dataframe(
    n_items: int,
    seed: int = DATA_SPLIT_SEED,
    val_seed: int = VAL_SEED,
) -> pd.DataFrame:
    """商品列の 3-fold (fit / val / test) 分割 DataFrame を生成する."""
    rng_test = np.random.default_rng(seed)
    indices = np.arange(n_items)
    rng_test.shuffle(indices)
    n_test = int(round(n_items * TEST_RATIO))
    test_idx = np.sort(indices[:n_test])
    train_idx = np.sort(indices[n_test:])

    rng_val = np.random.default_rng(val_seed)
    train_shuffled = train_idx.copy()
    rng_val.shuffle(train_shuffled)
    n_val = int(round(len(train_shuffled) * VAL_RATIO_OF_TRAIN))
    val_idx = np.sort(train_shuffled[:n_val])
    fit_idx = np.sort(train_shuffled[n_val:])

    fold = np.empty(n_items, dtype=object)
    fold[fit_idx] = "fit"
    fold[val_idx] = "val"
    fold[test_idx] = "test"
    split = np.where(fold == "test", "test", "train")

    return pd.DataFrame(
        {
            "book_index": np.arange(n_items),
            "split": split,
            "fold": fold,
        }
    )


def _compute_store_shares(
    r_raw: np.ndarray,
    b_df: pd.DataFrame,
    cols: np.ndarray,
) -> pd.DataFrame:
    """指定列 `cols` の商品のみから店舗ごとの部門・カテゴリ販売シェアを計算する."""
    groups = (("dept_id_", "dept_share_"), ("cat_id_", "cat_share_"))
    out: dict[str, np.ndarray] = {}
    for onehot_prefix, share_prefix in groups:
        names = [c for c in b_df.columns if c.startswith(onehot_prefix)]
        labels = b_df[names].to_numpy().argmax(axis=1)
        sub_r = r_raw[:, cols]
        sub_l = labels[cols]
        totals = np.stack(
            [sub_r[:, sub_l == g].sum(axis=1) for g in range(len(names))], axis=1
        )
        denom = np.maximum(totals.sum(axis=1, keepdims=True), 1e-12)
        frac = totals / denom
        for g, name in enumerate(names):
            out[share_prefix + name[len(onehot_prefix) :]] = frac[:, g]
    return pd.DataFrame(out)


def _compute_split_npmi(
    r_filt: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    """用途別周辺和によるリークなし NPMI 行列と観測マスクを計算する."""
    r_t = torch.from_numpy(r_filt.astype(np.float32))
    npmi_full, mask = compute_npmi(r_t)
    npmi = npmi_full.to(torch.float32).clone()

    fit_t = torch.as_tensor(fit_idx, dtype=torch.long)
    npmi_fit, _ = compute_npmi(r_t[:, fit_t])
    npmi[:, fit_t] = npmi_fit.to(torch.float32)

    fitval_idx = np.sort(np.concatenate([fit_idx, val_idx]))
    fitval_t = torch.as_tensor(fitval_idx, dtype=torch.long)
    npmi_fitval, _ = compute_npmi(r_t[:, fitval_t])
    val_pos = np.searchsorted(fitval_idx, val_idx)
    val_t = torch.as_tensor(val_idx, dtype=torch.long)
    npmi[:, val_t] = npmi_fitval[:, torch.as_tensor(val_pos, dtype=torch.long)].to(
        torch.float32
    )

    return npmi.contiguous(), mask.to(torch.bool).contiguous()


def preprocess_m5(
    raw_dir: Path,
    out_dir: Path,
    split_parquet: Path,
    *,
    tau: int = TAU,
) -> dict[str, object]:
    """M5 生データから学習・評価用ファイルを一括生成する."""
    sales_path = raw_dir / "sales_train_evaluation.csv"
    prices_path = raw_dir / "sell_prices.csv"
    if not sales_path.exists():
        raise FileNotFoundError(
            f"sales_train_evaluation.csv がありません: {sales_path}"
        )
    if not prices_path.exists():
        raise FileNotFoundError(f"sell_prices.csv がありません: {prices_path}")

    logger.info("M5 生データを読み込み: %s", raw_dir)
    sales = pd.read_csv(sales_path)
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    sales["total"] = sales[day_cols].sum(axis=1)

    r_df = sales.pivot_table(
        index="store_id",
        columns="item_id",
        values="total",
        aggfunc="sum",
        fill_value=0,
    ).sort_index()
    r_df = r_df.reindex(sorted(r_df.columns), axis=1)

    # 商品サイド情報 X_V (dept_id, cat_id one-hot + avg_price -> 11 次元)
    items_meta = (
        sales[["item_id", "dept_id", "cat_id"]].drop_duplicates().set_index("item_id")
    )
    b_df = pd.get_dummies(items_meta[["dept_id", "cat_id"]]).astype(int)
    prices = pd.read_csv(prices_path, usecols=["item_id", "sell_price"])
    price_avg = prices.groupby("item_id")["sell_price"].mean()
    b_df["avg_price"] = (
        price_avg.reindex(b_df.index).fillna(price_avg.median()).astype(float)
    )
    b_df = b_df.loc[r_df.columns].reset_index(drop=True)

    # 3-fold 商品分割 (fit / val / test)
    n_items = r_df.shape[1]
    split_df = make_split_dataframe(n_items=n_items)
    fit_idx = split_df.loc[split_df["fold"] == "fit", "book_index"].to_numpy(
        dtype=np.int64, copy=True
    )
    val_idx = split_df.loc[split_df["fold"] == "val", "book_index"].to_numpy(
        dtype=np.int64, copy=True
    )
    train_idx = np.sort(
        split_df.loc[split_df["split"] == "train", "book_index"].to_numpy(
            dtype=np.int64, copy=True
        )
    )

    # 店舗サイド情報 X_U (state 3 次元 + train 販売シェア 10 次元 -> 13 次元)
    stores_meta = (
        sales[["store_id", "state_id"]]
        .drop_duplicates()
        .sort_values(by="store_id")
        .set_index("store_id")
    )
    state_df = pd.get_dummies(stores_meta[["state_id"]], prefix="state").astype(int)
    state_df = state_df.loc[r_df.index].reset_index(drop=True)
    r_raw = r_df.to_numpy(dtype=np.float64)
    shares_df = _compute_store_shares(r_raw, b_df, train_idx)
    x_df = pd.concat([state_df, shares_df], axis=1)

    # tau フィルタ + リークなし NPMI 行列
    r_filt = r_raw.astype(np.float32, copy=True)
    r_filt[r_filt < float(tau)] = 0.0
    npmi, mask = _compute_split_npmi(r_filt, fit_idx=fit_idx, val_idx=val_idx)

    # 保存
    out_dir.mkdir(parents=True, exist_ok=True)
    split_parquet.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(r_filt).to_csv(out_dir / "R.csv", index=False, header=False)
    x_df.to_csv(out_dir / "X.csv", index=False)
    b_df.to_csv(out_dir / "B.csv", index=False)
    torch.save(npmi, out_dir / "npmi_matrix.pt")
    torch.save(mask, out_dir / "mask.pt")
    split_df.to_parquet(split_parquet, index=False)

    obs = npmi[mask]
    meta: dict[str, object] = {
        "dataset": "m5",
        "tau": tau,
        "R_shape": list(r_filt.shape),
        "X_shape": list(x_df.shape),
        "B_shape": list(b_df.shape),
        "n_observed": int(mask.sum().item()),
        "density": float(mask.float().mean().item()),
        "npmi_min": float(obs.min().item()),
        "npmi_max": float(obs.max().item()),
        "npmi_mean": float(obs.mean().item()),
        "split_counts": split_df["fold"].value_counts().to_dict(),
        "split_seed": DATA_SPLIT_SEED,
        "val_seed": VAL_SEED,
        "train_only_npmi": True,
        "train_only_store_shares": True,
    }
    (out_dir / "preprocess_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("前処理完了: %s", out_dir)
    logger.info(
        "  R=%s, X=%s, B=%s, split=%s",
        r_filt.shape,
        x_df.shape,
        b_df.shape,
        split_parquet,
    )
    return meta


def parse_args() -> argparse.Namespace:
    """コマンドライン引数を解析する."""
    parser = argparse.ArgumentParser(description="M5 Walmart 前処理スクリプト")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/m5/raw"),
        help="M5 生データディレクトリ (sales_train_evaluation.csv, sell_prices.csv)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/m5/processed"),
        help="前処理済み行列の出力ディレクトリ",
    )
    parser.add_argument(
        "--split-parquet",
        type=Path,
        default=Path("data/m5/data_split.parquet"),
        help="3-fold 商品分割ファイルの出力先",
    )
    parser.add_argument("--tau", type=int, default=TAU, help="最小販売数閾値 tau")
    return parser.parse_args()


def main() -> None:
    """メイン関数."""
    args = parse_args()
    meta = preprocess_m5(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        split_parquet=args.split_parquet,
        tau=args.tau,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
