"""ベースライン統一学習スクリプト (inductive cold-start 対応).

DropoutNet / ContentConcat / StoreMean (および参考用 VanillaMF / NMF) を学習し，
U.pt / V.pt (必要に応じて scores_full.pt) / train_log.json を出力する．

使用例:
    uv run python -m src.train_baseline \\
        --config configs/m5/dropoutnet.yaml \\
        --seed 0 \\
        --data-dir data/m5/processed \\
        --split-parquet data/m5/data_split.parquet \\
        --out outputs/m5/DropoutNet/seed_0
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from rich.logging import RichHandler
from sklearn.preprocessing import StandardScaler

from src.mf.baseline import NMFBaseline, VanillaMF
from src.mf.baseline_content_concat import (
    ContentConcatConfig,
    ContentConcatModel,
    fit_content_concat,
)
from src.mf.baseline_dropoutnet import DropoutNetBaseline, DropoutNetConfig
from src.mf.data_split import (
    apply_inductive_mask,
    build_column_mask,
    load_fold_indices,
    load_split_indices,
    summarize_split,
)

DEFAULT_SPLIT_PARQUET = Path("data/m5/data_split.parquet")
FREE_PARAM_BASELINES = {"nmf", "vanilla_mf"}

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(markup=True, rich_tracebacks=True)],
)


def set_seed(seed: int) -> None:
    """乱数シードを固定する."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: Path) -> dict[str, Any]:
    """YAML config を読み込む."""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_matrices(data_dir: Path) -> dict[str, Any]:
    """行列類 (npmi, mask, R_raw, X, B) を読み込む."""
    npmi = torch.load(data_dir / "npmi_matrix.pt", weights_only=True)
    mask = torch.load(data_dir / "mask.pt", weights_only=True)
    r_raw = pd.read_csv(data_dir / "R.csv", header=None).values.astype(np.float32)
    x = pd.read_csv(data_dir / "X.csv").values.astype(np.float32)
    b = pd.read_csv(data_dir / "B.csv").values.astype(np.float32)
    return {"npmi": npmi, "mask": mask, "R_raw": r_raw, "X": x, "B": b}


def _standardize(x: np.ndarray) -> np.ndarray:
    """列方向に StandardScaler を適用する."""
    scaler = StandardScaler()
    return scaler.fit_transform(x).astype(np.float32)


def train_vanilla_mf(
    cfg: dict[str, Any],
    data: dict[str, Any],
    seed: int,
    device: torch.device,
    out_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Vanilla MF を学習して U, V を返す."""
    del out_dir
    r_npmi = data["npmi"].to(device)
    mask_train = data["mask_train"].to(device)
    m, n = r_npmi.shape
    k = int(cfg["model"]["embedding_dim"])
    train = cfg["train"]

    model = VanillaMF(n_users=m, n_items=n, embedding_dim=k).to(device)
    opt = torch.optim.Adam(
        model.parameters(), lr=train["lr"], weight_decay=train.get("weight_decay", 0.0)
    )
    best = float("inf")
    patience = 0
    history: list[float] = []
    for epoch in range(train["epochs"]):
        opt.zero_grad()
        loss, _ = model.compute_loss(
            r_npmi, mask_train, lambda_reg=train.get("lambda_reg", 0.01)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), train.get("grad_clip_norm", 1.0)
        )
        opt.step()
        history.append(float(loss.item()))
        if epoch % train.get("verbose", 200) == 0:
            logger.info(f"  epoch {epoch:4d}: loss={loss.item():.5f}")
        if loss.item() + 1e-6 < best:
            best = float(loss.item())
            patience = 0
        else:
            patience += 1
            if patience >= train.get("early_stopping_patience", 200):
                logger.info(f"  early stopping at epoch {epoch}")
                break

    return (
        model.get_user_embeddings().cpu(),
        model.get_item_embeddings().cpu(),
        {"loss_history": history, "final_loss": best, "seed": seed},
    )


def train_nmf(
    cfg: dict[str, Any],
    data: dict[str, Any],
    seed: int,
    device: torch.device,
    out_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """NMF を学習して U, V を返す."""
    del device, out_dir
    r_npmi = data["npmi"].cpu().numpy().astype(np.float32).copy()
    r_npmi[:, data["test_indices"]] = 0.0
    k = int(cfg["model"]["embedding_dim"])
    train = cfg["train"]

    model = NMFBaseline(
        n_components=k,
        max_iter=train.get("max_iter", 500),
        init=train.get("init", None),
        random_state=seed,
    )
    model.fit(r_npmi)
    assert model.W is not None and model.H is not None
    u = torch.from_numpy(model.W.astype(np.float32))
    v = torch.from_numpy(model.H.T.astype(np.float32))
    final_loss = float(
        ((u.numpy() @ v.numpy().T - (r_npmi + model._shift)) ** 2).mean()
    )
    return (
        u,
        v,
        {"final_loss": final_loss, "seed": seed, "init": train.get("init", None)},
    )


def train_dropoutnet(
    cfg: dict[str, Any],
    data: dict[str, Any],
    seed: int,
    device: torch.device,
    out_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """DropoutNet を学習して U, V を返す."""
    del out_dir
    r_npmi = data["npmi"].to(device)
    mask_train = data["mask_train"].to(device)
    mask_val = data.get("mask_val")
    if mask_val is not None:
        mask_val = mask_val.to(device).float()
    x_user = torch.from_numpy(_standardize(data["X"])).to(device)
    x_item = torch.from_numpy(_standardize(data["B"])).to(device)

    model_cfg = cfg["model"]
    train = cfg["train"]
    dn_cfg = DropoutNetConfig(
        embedding_dim=int(model_cfg["embedding_dim"]),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        dropout_rate=float(model_cfg.get("dropout_rate", 0.5)),
        epochs=int(train["epochs"]),
        lr=float(train["lr"]),
        weight_decay=float(train.get("weight_decay", 1e-5)),
        grad_clip_norm=float(train.get("grad_clip_norm", 1.0)),
        warmup_epochs=int(train.get("warmup_epochs", 20)),
        early_stopping_patience=int(train.get("early_stopping_patience", 50)),
        lr_scheduler_patience=int(train.get("lr_scheduler_patience", 0)),
        lr_scheduler_factor=float(train.get("lr_scheduler_factor", 0.5)),
        lr_scheduler_min_lr=float(train.get("lr_scheduler_min_lr", 1e-6)),
        verbose=int(train.get("verbose", 50)),
        seed=seed,
    )

    m, n = r_npmi.shape
    model = DropoutNetBaseline(m, n, x_user.shape[1], x_item.shape[1], dn_cfg).to(
        device
    )
    result = model.fit(r_npmi, mask_train.float(), x_user, x_item, val_mask=mask_val)
    u, v = model.extract_uv(x_user, x_item)
    train_hist = result["train_loss_history"]
    return (
        u.cpu(),
        v.cpu(),
        {
            "loss_history": train_hist,
            "train_loss_history": train_hist,
            "val_loss_history": result["val_loss_history"],
            "final_loss": train_hist[-1] if train_hist else None,
            "best_epoch": result["best_epoch"],
            "best_val_loss": result["best_val_loss"],
            "stopped_early": result["stopped_early"],
            "restored_best_weights": result["restored_best_weights"],
            "seed": seed,
        },
    )


def train_content_concat(
    cfg: dict[str, Any],
    data: dict[str, Any],
    seed: int,
    device: torch.device,
    out_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """ContentConcat を学習して scores_full.pt およびダミー U, V を保存する."""
    r_npmi = data["npmi"].to(device)
    mask_train = data["mask_train"].to(device)
    mask_val = data.get("mask_val")
    if mask_val is not None:
        mask_val = mask_val.to(device)
    x_user = torch.from_numpy(_standardize(data["X"])).to(device)
    x_item = torch.from_numpy(_standardize(data["B"])).to(device)

    m = r_npmi.shape[0]
    n = x_item.shape[0]

    model_cfg = cfg.get("model", {})
    train = cfg["train"]
    cc_cfg = ContentConcatConfig(
        hidden_dims=tuple(model_cfg.get("hidden_dims", (256, 128))),
        dropout=float(model_cfg.get("dropout", 0.1)),
        epochs=int(train["epochs"]),
        batch_size=int(train.get("batch_size", 4096)),
        lr=float(train["lr"]),
        weight_decay=float(train.get("weight_decay", 1e-5)),
        grad_clip_norm=float(train.get("grad_clip_norm", 1.0)),
        warmup_epochs=int(train.get("warmup_epochs", 10)),
        early_stopping_patience=int(train.get("early_stopping_patience", 30)),
        lr_scheduler_patience=int(train.get("lr_scheduler_patience", 0)),
        lr_scheduler_factor=float(train.get("lr_scheduler_factor", 0.5)),
        lr_scheduler_min_lr=float(train.get("lr_scheduler_min_lr", 1e-6)),
        verbose=int(train.get("verbose", 50)),
        seed=seed,
    )

    model = ContentConcatModel(
        user_side_dim=x_user.shape[1],
        item_side_dim=x_item.shape[1],
        hidden_dims=cc_cfg.hidden_dims,
        dropout=cc_cfg.dropout,
    )
    result = fit_content_concat(
        model=model,
        r=r_npmi,
        mask=mask_train,
        x_user=x_user,
        x_item=x_item,
        config=cc_cfg,
        device=device,
        val_mask=mask_val,
    )

    scores_full = model.predict_full(x_user, x_item).cpu()
    scores_path = out_dir / "scores_full.pt"
    torch.save(scores_full.contiguous(), scores_path)
    logger.info(f"  scores_full 保存: {tuple(scores_full.shape)} -> {scores_path}")

    u_dummy = torch.zeros(m, 1, dtype=torch.float32)
    v_dummy = torch.zeros(n, 1, dtype=torch.float32)
    train_hist = result["train_loss_history"]
    log = {
        "loss_history": train_hist,
        "train_loss_history": train_hist,
        "val_loss_history": result["val_loss_history"],
        "final_loss": train_hist[-1] if train_hist else None,
        "best_epoch": result["best_epoch"],
        "best_val_loss": result["best_val_loss"],
        "stopped_early": result["stopped_early"],
        "restored_best_weights": result["restored_best_weights"],
        "seed": seed,
        "scores_full": "scores_full.pt",
    }
    return u_dummy, v_dummy, log


def train_store_mean(
    cfg: dict[str, Any],
    data: dict[str, Any],
    seed: int,
    device: torch.device,
    out_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """店舗行平均 baseline (rank-1 予測)."""
    del cfg, device, out_dir
    r_npmi = data["npmi"]
    mask_train = data["mask_train"]
    mask_bool = mask_train.bool() if mask_train.dtype != torch.bool else mask_train

    counts = mask_bool.sum(dim=1).clamp_min(1).to(r_npmi.dtype)
    sums = (r_npmi * mask_bool.to(r_npmi.dtype)).sum(dim=1)
    row_mean = (sums / counts).to(torch.float32)

    observed = mask_bool.sum(dim=1) > 0
    if (~observed).any():
        global_mean = (
            float(r_npmi[mask_bool].to(torch.float32).mean().item())
            if mask_bool.any()
            else 0.0
        )
        row_mean = torch.where(
            observed,
            row_mean,
            torch.tensor(global_mean, dtype=torch.float32),
        )

    m = row_mean.shape[0]
    n = r_npmi.shape[1]
    u = row_mean.view(m, 1).contiguous()
    v = torch.ones(n, 1, dtype=torch.float32)
    log = {
        "final_loss": None,
        "seed": seed,
        "row_mean_stats": {
            "min": float(row_mean.min().item()),
            "max": float(row_mean.max().item()),
            "mean": float(row_mean.mean().item()),
        },
    }
    return u, v, log


DISPATCH = {
    "vanilla_mf": train_vanilla_mf,
    "nmf": train_nmf,
    "dropoutnet": train_dropoutnet,
    "content_concat": train_content_concat,
    "store_mean": train_store_mean,
}


def parse_args() -> argparse.Namespace:
    """コマンドライン引数を解析する."""
    parser = argparse.ArgumentParser(description="ベースライン統一学習スクリプト")
    parser.add_argument(
        "--config", type=Path, required=True, help="baseline YAML config"
    )
    parser.add_argument("--seed", type=int, required=True, help="乱数シード")
    parser.add_argument("--out", type=Path, required=True, help="出力ディレクトリ")
    parser.add_argument(
        "--split-parquet",
        type=Path,
        default=DEFAULT_SPLIT_PARQUET,
        help="商品列 split parquet のパス",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="前処理済みデータディレクトリ (省略時は YAML の data.data_dir を使用)",
    )
    return parser.parse_args()


def main() -> None:
    """メイン関数."""
    args = parse_args()
    cfg = load_config(args.config)
    baseline = cfg["baseline"]
    if baseline not in DISPATCH:
        raise ValueError(f"未知の baseline: {baseline}")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        f"[bold blue]Baseline: {cfg.get('condition', baseline)} "
        f"seed={args.seed}[/bold blue]"
    )
    logger.info(f"  device: {device}")

    data_dir = (
        args.data_dir if args.data_dir is not None else Path(cfg["data"]["data_dir"])
    )
    data = load_matrices(data_dir)
    logger.info(
        f"  NPMI={tuple(data['npmi'].shape)}, X={data['X'].shape}, B={data['B'].shape}"
    )

    n_items = int(data["npmi"].shape[1])
    train_indices, test_indices = load_split_indices(
        args.split_parquet, n_items=n_items
    )
    mask = data["mask"]
    split_stats = summarize_split(train_indices, test_indices, n_items)
    data["train_indices"] = train_indices
    data["test_indices"] = test_indices
    n_obs_before = int(mask.sum().item())

    use_val_fold = True
    try:
        fit_indices, val_indices, test_indices_fold = load_fold_indices(
            args.split_parquet, n_items=n_items
        )
        if not np.array_equal(np.sort(test_indices), np.sort(test_indices_fold)):
            raise ValueError(
                "split_parquet の split 列と fold 列の test インデックスが不一致"
            )
    except (ValueError, FileNotFoundError) as exc:
        logger.warning(f"[bold yellow]WARNING[/bold yellow] fold 列未使用: {exc}")
        use_val_fold = False
        fit_indices = train_indices
        val_indices = np.array([], dtype=np.int64)

    if use_val_fold:
        mask_train = build_column_mask(mask, fit_indices)
        mask_val = build_column_mask(mask, val_indices)
    else:
        mask_train = apply_inductive_mask(mask, test_indices)
        mask_val = None

    data["mask_train"] = mask_train
    data["mask_val"] = mask_val
    data["fit_indices"] = fit_indices
    data["val_indices"] = val_indices

    n_obs_train = int(mask_train.sum().item())
    n_obs_val = int(mask_val.sum().item()) if mask_val is not None else 0

    if baseline in FREE_PARAM_BASELINES:
        logger.warning(
            f"[bold yellow]WARNING[/bold yellow] baseline={baseline} は "
            "free-parameter モデルのため inductive 評価の参考値となります．"
        )

    args.out.mkdir(parents=True, exist_ok=True)

    u, v, log = DISPATCH[baseline](cfg, data, args.seed, device, args.out)
    assert u.ndim == 2 and v.ndim == 2, "U, V は 2D である必要があります"

    torch.save(u.contiguous(), args.out / "U.pt")
    torch.save(v.contiguous(), args.out / "V.pt")
    log["config_path"] = str(args.config)
    log["baseline"] = baseline
    log["condition"] = cfg.get("condition", baseline)
    log["inductive"] = True
    log["split_parquet"] = str(args.split_parquet)
    log["n_items_total"] = split_stats["n_items_total"]
    log["n_train_items"] = split_stats["n_train_items"]
    log["n_test_items"] = split_stats["n_test_items"]
    log["n_fit_items"] = int(len(data["fit_indices"]))
    log["n_val_items"] = int(len(data["val_indices"]))
    log["n_observed_total"] = n_obs_before
    log["n_observed_train"] = n_obs_train
    log["n_observed_val"] = n_obs_val
    log["val_mse_early_stopping"] = use_val_fold

    with (args.out / "train_log.json").open("w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2, default=str)
    logger.info(f"[bold green]保存完了[/bold green]: {args.out}")


if __name__ == "__main__":
    main()
