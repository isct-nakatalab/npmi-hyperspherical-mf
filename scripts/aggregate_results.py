"""複数シード・複数条件の評価結果 (metrics.csv) を集計するスクリプト.

使用例:
    uv run python scripts/aggregate_results.py \\
        --results-root results/m5 \\
        --out results/m5/summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

METRIC_COLS = [
    "precision",
    "recall",
    "map",
    "ndcg",
    "hit_rate",
    "personalization",
    "aplt",
    "arp",
    "aclt",
    "gini",
    "head_ndcg",
    "tail_ndcg",
    "ps_recall_b000",
    "ps_recall_b025",
    "ps_recall_b050",
    "ps_recall_b075",
    "ps_recall_b100",
    "r2_train",
    "r2_test",
    "mae_train",
    "mae_test",
    "rho_store_train",
    "rho_store_test",
]


def aggregate_metrics(results_root: Path) -> pd.DataFrame:
    """`results_root/<Condition>/seed_*/metrics.csv` を集約し mean / std を計算する."""
    csv_files = sorted(results_root.glob("*/seed_*/metrics.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"metrics.csv が見つかりません: {results_root}/*/seed_*/metrics.csv"
        )

    frames = [pd.read_csv(path) for path in csv_files]
    merged = pd.concat(frames, ignore_index=True)
    present_cols = [c for c in METRIC_COLS if c in merged.columns]

    rows: list[dict[str, object]] = []
    for keys, group in merged.groupby(["condition", "k"], sort=True):
        assert isinstance(keys, tuple)
        condition, k = keys
        row: dict[str, object] = {
            "condition": str(condition),
            "k": int(k),
            "n_seeds": int(group["seed"].nunique()),
        }
        for col in present_cols:
            row[f"{col}_mean"] = float(group[col].mean())
            row[f"{col}_std"] = float(group[col].std(ddof=1)) if len(group) > 1 else 0.0
        rows.append(row)

    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    """コマンドライン引数を解析する."""
    parser = argparse.ArgumentParser(description="評価結果集計スクリプト")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results/m5"),
        help="results/<dataset> ディレクトリ",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/m5/summary.csv"),
        help="集計 CSV の出力先",
    )
    return parser.parse_args()


def main() -> None:
    """メイン関数."""
    args = parse_args()
    summary = aggregate_metrics(args.results_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out, index=False)
    print(f"保存完了: {args.out} ({len(summary)} 行)")


if __name__ == "__main__":
    main()
