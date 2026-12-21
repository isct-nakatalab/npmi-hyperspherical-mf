"""モデル非依存の統一評価スクリプト.

学習済みチェックポイント (`U.pt`, `V.pt`, および任意で `scores_full.pt`) に対し，
ランキング指標 (`Precision@K`, `Recall@K`, `MAP@K`, `NDCG@K`, `Hit@K`,
`Personalization@K`)，人気バイアス指標 (`APLT`, `ARP`, `ACLT`, `Gini`,
`PS-Recall@K`, `head/tail-NDCG`)，および再構成指標 (`R^2`, `MAE`, `rho_store`)
を一括算出して `metrics.csv` に保存する．

使用例:
    uv run python -m src.eval_unified \\
        --checkpoint outputs/m5/Full/seed_0 \\
        --data-dir data/m5/processed \\
        --split-parquet data/m5/data_split.parquet \\
        --condition Full \\
        --seed 0 \\
        --out results/m5/Full/seed_0
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table
from sklearn.model_selection import train_test_split

from src.evaluation_extended import (
    _top_k_indices,
    aclt,
    aplt,
    arp,
    build_head_tail_masks,
    head_tail_sliced_ndcg,
    personalization,
    ps_recall_sweep,
    recommendation_gini,
    spearman_rho_store,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(markup=True, rich_tracebacks=True)],
)
console = Console()

DEFAULT_K_VALUES: tuple[int, ...] = (5, 10, 20, 50, 100)
DEFAULT_BETAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_HEAD_RATIO: float = 0.20
DEFAULT_DATA_SPLIT_SEED: int = 42
DEFAULT_TEST_SIZE: float = 0.20


@dataclass(frozen=True)
class RankingMetrics:
    """ランキング評価指標 (K ごと)."""

    k: int
    precision: float
    recall: float
    ndcg: float
    hit_rate: float
    map: float
    n_users_scored: int


@dataclass(frozen=True)
class ReconstructionMetrics:
    """再構成指標 (split ごと)."""

    split: str
    r2: float
    mae: float
    rho_store: float
    n_observations: int


def _resolve_index_col(df: pd.DataFrame) -> str:
    """インデックス列名 (item_index または book_index) を返す."""
    if "item_index" in df.columns:
        return "item_index"
    if "book_index" in df.columns:
        return "book_index"
    raise ValueError(
        "split parquet に 'item_index' または 'book_index' 列がありません: "
        f"columns={df.columns.tolist()}"
    )


def load_or_create_split(
    parquet_path: Path,
    n_items: int,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    data_split_seed: int = DEFAULT_DATA_SPLIT_SEED,
) -> pd.DataFrame:
    """商品列の 80/20 split を読み込む (存在しなければ新規生成)."""
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        logger.info(f"  split parquet 読み込み: {parquet_path} ({len(df)} 行)")
        return df

    logger.info(f"  split parquet を新規生成: {parquet_path}")
    indices = np.arange(n_items)
    train_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=data_split_seed
    )
    df = (
        pd.DataFrame(
            {
                "item_index": np.concatenate([train_idx, test_idx]),
                "split": ["train"] * len(train_idx) + ["test"] * len(test_idx),
            }
        )
        .sort_values("item_index")
        .reset_index(drop=True)
    )
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)
    return df


def load_item_popularity(
    data_dir: Path,
    n_items: int,
    popularity_parquet: Path | None = None,
) -> np.ndarray:
    """各商品の人気度ベクトル (n_items,) を読み込む.

    `popularity_parquet` が指定された場合はその `popularity` 列を使用し，
    省略時は `data_dir / "R.csv"` の列和 (全店舗の合計販売数) を用いる．
    """
    if popularity_parquet is not None:
        df = pd.read_parquet(popularity_parquet)
        if len(df) != n_items:
            raise ValueError(
                f"popularity 行数 {len(df)} が商品数 {n_items} と一致しません"
            )
        return df["popularity"].to_numpy(dtype=np.float64)

    r_path = data_dir / "R.csv"
    if not r_path.exists():
        raise FileNotFoundError(
            f"人気度計算に必要な R.csv が見つかりません: {r_path} "
            "(または --popularity-parquet を指定してください)"
        )
    r_raw = pd.read_csv(r_path, header=None).to_numpy(dtype=np.float64)
    if r_raw.shape[1] != n_items:
        raise ValueError(
            f"R.csv の列数 {r_raw.shape[1]} が商品数 {n_items} と一致しません"
        )
    return r_raw.sum(axis=0)


def dcg_at_k(relevances: np.ndarray, k: int) -> float:
    """DCG@K."""
    relevances = relevances[:k]
    if relevances.size == 0:
        return 0.0
    discounts = np.log2(np.arange(relevances.size) + 2)
    return float((relevances / discounts).sum())


def ndcg_at_k(predicted_ranks: np.ndarray, ground_truth: np.ndarray, k: int) -> float:
    """NDCG@K."""
    predicted_relevances = ground_truth[predicted_ranks[:k]]
    ideal_relevances = np.sort(ground_truth)[::-1][:k]
    actual = dcg_at_k(predicted_relevances, k)
    ideal = dcg_at_k(ideal_relevances, k)
    return actual / ideal if ideal > 0 else 0.0


def average_precision_at_k(
    predicted_ranks: np.ndarray, ground_truth: np.ndarray, k: int
) -> float:
    """AP@K (Average Precision at K)."""
    n_relevant = int(ground_truth.sum())
    if n_relevant == 0:
        return 0.0
    hits = ground_truth[predicted_ranks[:k]].astype(np.float32)
    cumulative_hits = np.cumsum(hits)
    positions = np.arange(1, len(hits) + 1, dtype=np.float32)
    return float((cumulative_hits / positions * hits).sum()) / n_relevant


def compute_ranking_metrics(
    scores_pred: np.ndarray,
    ground_truth: np.ndarray,
    k_values: tuple[int, ...],
    tie_break_seed: int | None = None,
) -> list[RankingMetrics]:
    """全店舗の平均ランキング指標を計算する."""
    m = scores_pred.shape[0]
    binary_gt = (ground_truth > 0).astype(np.float32)
    tie_key: np.ndarray | None = None
    if tie_break_seed is not None:
        tie_key = np.random.default_rng(tie_break_seed).random(scores_pred.shape)

    results: list[RankingMetrics] = []
    for k in k_values:
        precisions: list[float] = []
        recalls: list[float] = []
        ndcgs: list[float] = []
        hits: list[float] = []
        aps: list[float] = []
        for user_idx in range(m):
            gt_user = binary_gt[user_idx]
            n_relevant = int(gt_user.sum())
            if n_relevant == 0:
                continue
            if tie_key is None:
                predicted_ranks = np.argsort(scores_pred[user_idx])[::-1]
            else:
                predicted_ranks = np.lexsort(
                    (tie_key[user_idx], -scores_pred[user_idx])
                )
            top_k = predicted_ranks[:k]
            hit_count = int(gt_user[top_k].sum())
            precisions.append(hit_count / k)
            recalls.append(hit_count / n_relevant)
            hits.append(1.0 if hit_count > 0 else 0.0)
            ndcgs.append(ndcg_at_k(predicted_ranks, gt_user, k))
            aps.append(average_precision_at_k(predicted_ranks, gt_user, k))

        results.append(
            RankingMetrics(
                k=k,
                precision=float(np.mean(precisions)) if precisions else 0.0,
                recall=float(np.mean(recalls)) if recalls else 0.0,
                ndcg=float(np.mean(ndcgs)) if ndcgs else 0.0,
                hit_rate=float(np.mean(hits)) if hits else 0.0,
                map=float(np.mean(aps)) if aps else 0.0,
                n_users_scored=len(precisions),
            )
        )
    return results


def compute_reconstruction(
    predicted: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    split_name: str,
) -> ReconstructionMetrics:
    """マスク付き R^2 / MAE / rho_store を計算する."""
    if mask.sum() == 0:
        return ReconstructionMetrics(
            split=split_name,
            r2=0.0,
            mae=0.0,
            rho_store=float("nan"),
            n_observations=0,
        )
    target_obs = target[mask]
    pred_obs = predicted[mask]
    diff = pred_obs - target_obs
    ss_res = float((diff**2).sum())
    ss_tot = float(((target_obs - target_obs.mean()) ** 2).sum())
    r2 = float("nan") if ss_tot == 0.0 else 1.0 - ss_res / ss_tot
    mae = float(np.abs(diff).mean())
    rho = spearman_rho_store(predicted, target, mask)
    return ReconstructionMetrics(
        split=split_name,
        r2=r2,
        mae=mae,
        rho_store=rho,
        n_observations=int(mask.sum()),
    )


def compute_popularity_metrics(
    scores_test: np.ndarray,
    ground_truth_test: np.ndarray,
    popularity_test: np.ndarray,
    k_values: tuple[int, ...],
    *,
    head_ratio: float = DEFAULT_HEAD_RATIO,
    betas: tuple[float, ...] = DEFAULT_BETAS,
    tie_break_seed: int | None = None,
) -> dict[int, dict[str, float]]:
    """K ごとの人気バイアス・多様性・ロングテール指標を計算する."""
    targets = (ground_truth_test > 0).astype(np.float32)
    head_mask, tail_mask, _ = build_head_tail_masks(
        popularity_test, head_ratio=head_ratio
    )
    n_items = scores_test.shape[1]
    by_k: dict[int, dict[str, float]] = {}

    for k in k_values:
        top = _top_k_indices(scores_test, k, tie_break_seed=tie_break_seed)
        ht = head_tail_sliced_ndcg(
            scores_test,
            targets,
            head_mask,
            tail_mask,
            k,
            tie_break_seed=tie_break_seed,
        )
        ps = ps_recall_sweep(
            scores_test,
            targets,
            popularity_test,
            k=k,
            betas=betas,
            tie_break_seed=tie_break_seed,
        )
        row: dict[str, float] = {
            "personalization": personalization(top),
            "aplt": aplt(top, tail_mask),
            "arp": arp(top, popularity_test),
            "aclt": aclt(top, tail_mask),
            "gini": recommendation_gini(top, n_items),
            "head_ndcg": ht["head_ndcg"],
            "tail_ndcg": ht["tail_ndcg"],
        }
        for beta in betas:
            row[f"ps_recall_b{int(round(beta * 100)):03d}"] = ps[float(beta)]
        by_k[k] = row

    return by_k


def load_checkpoint(
    checkpoint_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """checkpoint ディレクトリから U.pt / V.pt (任意で scores_full.pt) を読み込む."""
    u_path = checkpoint_dir / "U.pt"
    v_path = checkpoint_dir / "V.pt"
    if not u_path.exists() or not v_path.exists():
        raise FileNotFoundError(f"U.pt または V.pt が見つかりません: {checkpoint_dir}")
    u = torch.load(u_path, weights_only=True, map_location="cpu")
    v = torch.load(v_path, weights_only=True, map_location="cpu")

    scores_full: torch.Tensor | None = None
    scores_path = checkpoint_dir / "scores_full.pt"
    if scores_path.exists():
        scores_full = torch.load(scores_path, weights_only=True, map_location="cpu")
        logger.info(
            f"  scores_full.pt 検出: {tuple(scores_full.shape)} "
            "(U @ V.T の代わりに使用)"
        )
    return u, v, scores_full


def evaluate_checkpoint(
    u: torch.Tensor,
    v: torch.Tensor,
    r_npmi: torch.Tensor,
    mask: torch.Tensor,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    k_values: tuple[int, ...],
    *,
    popularity: np.ndarray | None = None,
    scores_full: torch.Tensor | None = None,
    tie_break_seed: int | None = None,
) -> tuple[
    list[RankingMetrics],
    ReconstructionMetrics,
    ReconstructionMetrics,
    dict[int, dict[str, float]],
]:
    """checkpoint からランキング・再構成・人気バイアス指標を一括計算する."""
    r_np = r_npmi.detach().cpu().numpy().astype(np.float32)
    mask_np = mask.detach().cpu().numpy().astype(bool)

    if scores_full is not None:
        if tuple(scores_full.shape) != tuple(r_npmi.shape):
            raise ValueError(
                f"scores_full shape {tuple(scores_full.shape)} が "
                f"NPMI shape {tuple(r_npmi.shape)} と不一致"
            )
        scores_np = scores_full.detach().cpu().numpy().astype(np.float32)
        scores_train = scores_np[:, train_indices]
        scores_test = scores_np[:, test_indices]
    else:
        if u.shape[0] != r_npmi.shape[0]:
            raise ValueError(
                f"U の行数 {u.shape[0]} が NPMI の行数 {r_npmi.shape[0]} と不一致"
            )
        if v.shape[0] != r_npmi.shape[1]:
            raise ValueError(
                f"V の行数 {v.shape[0]} が NPMI の列数 {r_npmi.shape[1]} と不一致"
            )
        u_np = u.detach().cpu().numpy().astype(np.float32)
        v_np = v.detach().cpu().numpy().astype(np.float32)
        scores_test = u_np @ v_np[test_indices].T
        scores_train = u_np @ v_np[train_indices].T

    ground_truth_test = r_np[:, test_indices]
    ground_truth_train = r_np[:, train_indices]

    ranking = compute_ranking_metrics(
        scores_test, ground_truth_test, k_values, tie_break_seed=tie_break_seed
    )
    recon_train = compute_reconstruction(
        scores_train, ground_truth_train, mask_np[:, train_indices], "train"
    )
    recon_test = compute_reconstruction(
        scores_test, ground_truth_test, mask_np[:, test_indices], "test"
    )

    pop_metrics: dict[int, dict[str, float]] = {}
    if popularity is not None:
        pop_metrics = compute_popularity_metrics(
            scores_test,
            ground_truth_test,
            popularity[test_indices],
            k_values,
            tie_break_seed=tie_break_seed,
        )

    return ranking, recon_train, recon_test, pop_metrics


def render_metrics_table(
    ranking: list[RankingMetrics],
    recon_train: ReconstructionMetrics,
    recon_test: ReconstructionMetrics,
    pop_metrics: dict[int, dict[str, float]],
    title: str,
) -> None:
    """rich.table で評価指標を表示する."""
    table = Table(title=title)
    table.add_column("K", style="cyan")
    table.add_column("Prec@K", style="green")
    table.add_column("Rec@K", style="green")
    table.add_column("MAP@K", style="green")
    table.add_column("NDCG@K", style="green")
    if pop_metrics:
        table.add_column("Pers@K", style="magenta")
        table.add_column("APLT", style="magenta")
        table.add_column("ARP", style="magenta")
        table.add_column("TailNDCG", style="magenta")

    for m in ranking:
        row = [
            str(m.k),
            f"{m.precision:.4f}",
            f"{m.recall:.4f}",
            f"{m.map:.4f}",
            f"{m.ndcg:.4f}",
        ]
        if pop_metrics and m.k in pop_metrics:
            pm = pop_metrics[m.k]
            row.extend(
                [
                    f"{pm['personalization']:.4f}",
                    f"{pm['aplt']:.4f}",
                    f"{pm['arp']:.1f}",
                    f"{pm['tail_ndcg']:.4f}",
                ]
            )
        table.add_row(*row)

    console.print(table)
    console.print(
        f"[yellow]Reconstruction[/yellow] "
        f"R2(train={recon_train.r2:.5f}, test={recon_test.r2:.5f}) "
        f"rho_store(test={recon_test.rho_store:.5f})"
    )


def save_metrics_csv(
    ranking: list[RankingMetrics],
    recon_train: ReconstructionMetrics,
    recon_test: ReconstructionMetrics,
    out_path: Path,
    *,
    condition: str,
    seed: int,
    pop_metrics: dict[int, dict[str, float]] | None = None,
) -> None:
    """全指標を統一フォーマットの CSV で保存する."""
    rows: list[dict[str, object]] = []
    for r in ranking:
        row: dict[str, object] = {
            "condition": condition,
            "seed": seed,
            "k": r.k,
            "precision": r.precision,
            "recall": r.recall,
            "map": r.map,
            "ndcg": r.ndcg,
            "hit_rate": r.hit_rate,
            "n_users_scored": r.n_users_scored,
            "r2_train": recon_train.r2,
            "r2_test": recon_test.r2,
            "mae_train": recon_train.mae,
            "mae_test": recon_test.mae,
            "rho_store_train": recon_train.rho_store,
            "rho_store_test": recon_test.rho_store,
            "n_train_observations": recon_train.n_observations,
            "n_test_observations": recon_test.n_observations,
        }
        if pop_metrics and r.k in pop_metrics:
            row.update(pop_metrics[r.k])
        rows.append(row)
    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)


def parse_args() -> argparse.Namespace:
    """コマンドライン引数を解析する."""
    parser = argparse.ArgumentParser(description="モデル非依存の統一評価スクリプト")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="U.pt, V.pt を含むチェックポイントディレクトリ",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="npmi_matrix.pt, mask.pt, R.csv を含むデータディレクトリ",
    )
    parser.add_argument(
        "--split-parquet",
        type=Path,
        required=True,
        help="商品列 split parquet のパス",
    )
    parser.add_argument(
        "--popularity-parquet",
        type=Path,
        default=None,
        help="商品人気度 parquet のパス (省略時は data-dir/R.csv の列和を使用)",
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=list(DEFAULT_K_VALUES),
        help="評価対象 K のリスト",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="metrics.csv の出力先ディレクトリ",
    )
    parser.add_argument("--condition", type=str, default="Full", help="実験条件ラベル")
    parser.add_argument("--seed", type=int, default=0, help="乱数シード (記録用)")
    parser.add_argument(
        "--tie-break-seed",
        type=int,
        default=None,
        help="同スコアのランダムタイブレーク用シード (StoreMean 等の評価向け)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=DEFAULT_TEST_SIZE,
        help="テスト比率 (split 新規生成時のみ)",
    )
    parser.add_argument(
        "--data-split-seed",
        type=int,
        default=DEFAULT_DATA_SPLIT_SEED,
        help="分割シード (split 新規生成時のみ)",
    )
    return parser.parse_args()


def main() -> None:
    """メイン関数."""
    args = parse_args()
    k_values = tuple(sorted(set(args.k_values)))

    logger.info("[bold blue]Unified Evaluation[/bold blue]")
    logger.info(f"  checkpoint: {args.checkpoint}")
    logger.info(f"  data-dir: {args.data_dir}")
    logger.info(f"  condition: {args.condition}, seed: {args.seed}")

    r_npmi = torch.load(args.data_dir / "npmi_matrix.pt", weights_only=True)
    mask = torch.load(args.data_dir / "mask.pt", weights_only=True)
    n_items = r_npmi.shape[1]

    split_df = load_or_create_split(
        args.split_parquet,
        n_items,
        test_size=args.test_size,
        data_split_seed=args.data_split_seed,
    )
    idx_col = _resolve_index_col(split_df)
    train_indices = split_df.loc[split_df["split"] == "train", idx_col].to_numpy(
        dtype=np.int64, copy=True
    )
    test_indices = split_df.loc[split_df["split"] == "test", idx_col].to_numpy(
        dtype=np.int64, copy=True
    )

    popularity = load_item_popularity(
        args.data_dir, n_items, popularity_parquet=args.popularity_parquet
    )
    u, v, scores_full = load_checkpoint(args.checkpoint)

    ranking, recon_train, recon_test, pop_metrics = evaluate_checkpoint(
        u,
        v,
        r_npmi,
        mask,
        train_indices,
        test_indices,
        k_values,
        popularity=popularity,
        scores_full=scores_full,
        tie_break_seed=args.tie_break_seed,
    )

    render_metrics_table(
        ranking,
        recon_train,
        recon_test,
        pop_metrics,
        title=f"{args.condition} (seed={args.seed})",
    )

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    save_metrics_csv(
        ranking,
        recon_train,
        recon_test,
        out_dir / "metrics.csv",
        condition=args.condition,
        seed=args.seed,
        pop_metrics=pop_metrics,
    )
    logger.info(f"[bold green]保存完了[/bold green]: {out_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()
