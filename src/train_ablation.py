"""提案手法およびアブレーション条件の学習スクリプト.

Inductive cold-start 設定のもと，学習時に test 商品列を観測マスクから除外し，
fit 列で学習・val 列の MSE で早期終了と最良重み復元を行う．

使用例:
    uv run python -m src.train_ablation \\
        --config configs/m5/full.yaml \\
        --seed 0 \\
        --data-dir data/m5/processed \\
        --split-parquet data/m5/data_split.parquet \\
        --out outputs/m5/Full/seed_0
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from rich.logging import RichHandler
from sklearn.preprocessing import StandardScaler

from src.mf.ablation_models import NPMISphereModelFlex, VanillaMFFree
from src.mf.data_split import (
    apply_inductive_mask,
    build_column_mask,
    load_fold_indices,
    load_split_indices,
    summarize_split,
)
from src.mf.model import MFSideInfo_norm, NPMISphereModel
from src.mf.trainer import (
    BaseTrainer,
    MFSINormTrainConfig,
    MFSINormTrainer,
    NPMISphereTrainConfig,
)

DEFAULT_SPLIT_PARQUET = Path("data/m5/data_split.parquet")

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(markup=True, rich_tracebacks=True)],
)


FlexAblationModel = NPMISphereModel | NPMISphereModelFlex | VanillaMFFree


@dataclass
class FlexAblationTrainConfig(NPMISphereTrainConfig):
    """Flex 系モデル用学習設定."""


class FlexAblationTrainer(BaseTrainer[FlexAblationModel, FlexAblationTrainConfig]):
    """NPMISphereModel / NPMISphereModelFlex / VanillaMFFree 用トレーナー."""

    def _default_config(self) -> FlexAblationTrainConfig:
        """デフォルト設定を返す."""
        return FlexAblationTrainConfig()

    def _init_term_history(self) -> dict[str, list[float]]:
        """損失項履歴の初期構造を返す."""
        return {"mf_loss": []}

    def _compute_loss(
        self,
        R: torch.Tensor,
        X: torch.Tensor,
        B: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """損失を計算する."""
        return self.model.compute_loss(R, X, B, mask)

    def fit(
        self,
        R: torch.Tensor,
        X: torch.Tensor,
        B: torch.Tensor,
        mask: torch.Tensor,
        device: torch.device | str | None = None,
        val_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """学習して (U, V, train_log) を返す."""
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            device = torch.device(device)

        if self.config.seed is not None:
            torch.manual_seed(self.config.seed)

        self.model.to(device)
        R = R.to(device)
        X = X.to(device)
        B = B.to(device)
        mask = mask.to(device)
        if val_mask is not None:
            val_mask = val_mask.to(device)

        def compute_loss_fn() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return self._compute_loss(R, X, B, mask)

        val_loss_fn: Callable[[], float] | None = None
        if val_mask is not None:
            val_mask_float = val_mask.float()
            n_val = val_mask_float.sum().clamp(min=1.0)

            def _val_loss_fn() -> float:
                """val 列の MSE を返す."""
                U, V = self.model.forward(X, B)
                R_hat = U @ V.T
                sq_err = ((R - R_hat) ** 2) * val_mask_float
                return float((sq_err.sum() / n_val).item())

            val_loss_fn = _val_loss_fn

        base_result = self._training_loop(
            compute_loss_fn,
            val_loss_fn=val_loss_fn,
            val_eval_interval=1,
            restore_best_weights=True,
        )

        self.model.eval()
        U = self.model.get_user_embeddings(X).detach().cpu()
        V = self.model.get_item_embeddings(B).detach().cpu()

        train_log: dict[str, Any] = {
            "final_loss": float(base_result.final_loss),
            "best_epoch": int(base_result.best_epoch),
            "stopped_early": bool(base_result.stopped_early),
            "num_epochs_run": len(base_result.loss_history),
            "loss_history": base_result.loss_history,
            "val_loss_history": base_result.val_loss_history,
            "best_val_loss": base_result.best_val_loss,
            "restored_best_weights": bool(base_result.restored_best_weights),
        }
        return U, V, train_log


def build_model_and_trainer(
    config: dict[str, Any],
    seed: int,
    user_side_dim: int,
    item_side_dim: int,
    n_users: int,
    n_items: int,
) -> tuple[nn.Module, Any]:
    """YAML config から (model, trainer) を構築する."""
    condition: str = config["condition"]
    model_class: str = config["model_class"]
    train_cfg = config["train"]
    embedding_dim: int = int(config["model"]["embedding_dim"])
    mlp_hidden_dim = config["model"].get("mlp_hidden_dim")
    use_l2_norm: bool = bool(config.get("use_l2_norm", True))
    weight_decay: float = float(config.get("weight_decay", 0.0))
    frobenius_lambda: float = float(config.get("frobenius_lambda", 0.0))

    optimizer_kwargs: dict[str, float] = {}
    if weight_decay > 0:
        optimizer_kwargs["weight_decay"] = weight_decay

    common_kwargs: dict[str, Any] = dict(
        seed=seed,
        epochs=int(train_cfg["epochs"]),
        lr=float(train_cfg["lr"]),
        grad_clip_norm=float(train_cfg["grad_clip_norm"]),
        warmup_epochs=int(train_cfg["warmup_epochs"]),
        early_stopping_patience=int(train_cfg["early_stopping_patience"]),
        lr_scheduler_patience=int(train_cfg["lr_scheduler_patience"]),
        lr_scheduler_factor=float(train_cfg["lr_scheduler_factor"]),
        verbose=int(train_cfg.get("verbose", 500)),
        optimizer_kwargs=optimizer_kwargs,
    )

    if model_class == "NPMISphereModel":
        flex_model: FlexAblationModel
        if condition == "Full":
            flex_model = NPMISphereModel(
                user_side_dim=user_side_dim,
                item_side_dim=item_side_dim,
                embedding_dim=embedding_dim,
                mlp_hidden_dim=mlp_hidden_dim,
            )
        else:
            flex_model = NPMISphereModelFlex(
                user_side_dim=user_side_dim,
                item_side_dim=item_side_dim,
                embedding_dim=embedding_dim,
                mlp_hidden_dim=mlp_hidden_dim,
                use_l2_norm=use_l2_norm,
                frobenius_lambda=frobenius_lambda,
            )
        trainer_config = FlexAblationTrainConfig(**common_kwargs)
        trainer: Any = FlexAblationTrainer(flex_model, trainer_config)
        return flex_model, trainer

    if model_class == "VanillaMFFree":
        free_model = VanillaMFFree(
            n_users=n_users,
            n_items=n_items,
            embedding_dim=embedding_dim,
            use_l2_norm=use_l2_norm,
            frobenius_lambda=frobenius_lambda,
        )
        trainer_config = FlexAblationTrainConfig(**common_kwargs)
        trainer = FlexAblationTrainer(free_model, trainer_config)
        return free_model, trainer

    if model_class == "MFSideInfo_norm":
        soft_model = MFSideInfo_norm(
            n_users=n_users,
            n_items=n_items,
            embedding_dim=embedding_dim,
            user_side_dim=user_side_dim,
            item_side_dim=item_side_dim,
        )
        lambda_user = float(config.get("lambda_user", 0.1))
        lambda_item = float(config.get("lambda_item", 0.1))
        trainer_config = MFSINormTrainConfig(
            **common_kwargs,
            lambda_user=lambda_user,
            lambda_item=lambda_item,
        )
        trainer = MFSINormTrainer(soft_model, trainer_config)
        return soft_model, trainer

    raise ValueError(f"未知の model_class: {model_class}")


def load_matrices(
    data_dir: Path,
    use_npmi: bool,
    device: torch.device,
    apply_tanh: bool = True,
    zscore_cols: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """学習に必要な行列群 (R, mask, X, B) を読み込む."""
    mask = torch.load(data_dir / "mask.pt", weights_only=True).to(device)

    if use_npmi:
        R = torch.load(data_dir / "npmi_matrix.pt", weights_only=True).to(device)
        logger.info(
            f"  R_NPMI: {tuple(R.shape)} (range: {R.min():.3f} ~ {R.max():.3f})"
        )
    else:
        r_raw = pd.read_csv(data_dir / "R.csv", header=None).values.astype("float32")
        mask_np = mask.detach().cpu().numpy().astype(bool)
        if zscore_cols is None:
            observed = r_raw[mask_np]
        else:
            observed = r_raw[:, zscore_cols][mask_np[:, zscore_cols]]
        mean = float(observed.mean())
        std = float(observed.std()) if observed.std() > 0 else 1.0
        r_zscore = (r_raw - mean) / std
        if apply_tanh:
            r_processed = torch.tanh(torch.from_numpy(r_zscore)).numpy()
            label = "R_raw -> z-score -> tanh"
        else:
            r_processed = r_zscore.astype("float32")
            label = "R_raw -> z-score"
        r_processed[~mask_np] = 0.0
        R = torch.tensor(r_processed, dtype=torch.float32, device=device)
        logger.info(
            f"  {label}: {tuple(R.shape)} (mean={mean:.3f}, std={std:.3f}, "
            f"range: {R.min():.3f} ~ {R.max():.3f})"
        )

    x_raw = pd.read_csv(data_dir / "X.csv").values
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_raw)
    X = torch.tensor(x_scaled, dtype=torch.float32, device=device)

    b_raw = pd.read_csv(data_dir / "B.csv").values
    B = torch.tensor(b_raw, dtype=torch.float32, device=device)

    logger.info(f"  mask: {tuple(mask.shape)} (有効: {int(mask.sum().item()):,})")
    logger.info(f"  X: {tuple(X.shape)}, B: {tuple(B.shape)}")
    return R, mask, X, B


def set_seed(seed: int) -> None:
    """乱数シードを固定する."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    """コマンドライン引数を解析する."""
    parser = argparse.ArgumentParser(
        description="提案手法・アブレーション学習スクリプト"
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="条件 YAML (例: configs/m5/full.yaml)",
    )
    parser.add_argument("--seed", type=int, required=True, help="乱数シード")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="出力ディレクトリ (U.pt, V.pt, train_log.json を保存)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="前処理済みデータディレクトリ (省略時は YAML の data.data_dir を使用)",
    )
    parser.add_argument(
        "--split-parquet",
        type=Path,
        default=DEFAULT_SPLIT_PARQUET,
        help="商品列 split parquet のパス",
    )
    return parser.parse_args()


def main() -> None:
    """メイン関数."""
    args = parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)

    condition: str = config["condition"]
    data_dir = args.data_dir or Path(config["data"]["data_dir"])

    logger.info(f"[bold blue]Ablation 学習[/bold blue] condition={condition}")
    logger.info(f"  config: {args.config}, seed: {args.seed}")
    logger.info(f"  data_dir: {data_dir}, out: {args.out}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"  device: {device}")

    set_seed(args.seed)

    use_npmi: bool = bool(config.get("use_npmi", True))
    apply_tanh: bool = bool(config.get("apply_tanh", True))
    R, mask, X, B = load_matrices(data_dir, use_npmi, device, apply_tanh=apply_tanh)

    n_users, user_side_dim = X.shape
    n_items, item_side_dim = B.shape

    train_indices, test_indices = load_split_indices(
        args.split_parquet, n_items=n_items
    )
    split_stats = summarize_split(train_indices, test_indices, n_items)
    logger.info(
        f"  inductive split: train={split_stats['n_train_items']}, "
        f"test={split_stats['n_test_items']}"
    )

    mask_val: torch.Tensor | None = None
    try:
        fit_indices, val_indices, test_indices_fold = load_fold_indices(
            args.split_parquet, n_items=n_items
        )
    except ValueError:
        logger.warning(
            "[bold yellow]fold 列が無いため val 早期終了を無効化します．[/bold yellow]"
        )
        mask_train = apply_inductive_mask(mask, test_indices)
        n_obs_before = int(mask.sum().item())
    else:
        if not use_npmi and bool(config.get("zscore_fit_only", False)):
            R, _, _, _ = load_matrices(
                data_dir,
                use_npmi,
                device,
                apply_tanh=apply_tanh,
                zscore_cols=np.asarray(fit_indices),
            )
            logger.info("  zscore_fit_only: fit 列の観測のみで z-score を計算")
        mask_train = build_column_mask(mask, fit_indices)
        mask_val = build_column_mask(mask, val_indices)
        n_obs_before = int(mask.sum().item())
        logger.info(
            f"  fold split: fit={len(fit_indices)}, val={len(val_indices)}, "
            f"test={len(test_indices_fold)}"
        )

    free_param_conditions = {"wo_side", "soft_side"}
    if condition in free_param_conditions:
        logger.warning(
            f"[bold yellow]WARNING[/bold yellow] condition={condition} は "
            "free-parameter モデルのため inductive 評価の参考値となります．"
        )

    model, trainer = build_model_and_trainer(
        config=config,
        seed=args.seed,
        user_side_dim=user_side_dim,
        item_side_dim=item_side_dim,
        n_users=n_users,
        n_items=n_items,
    )
    trainer.config = dataclasses.replace(trainer.config, seed=args.seed)

    if isinstance(trainer, FlexAblationTrainer):
        U, V, train_log = trainer.fit(
            R, X, B, mask_train, device=device, val_mask=mask_val
        )
    elif isinstance(trainer, MFSINormTrainer):
        assert isinstance(model, MFSideInfo_norm)
        R_train = R.clone()
        R_train[:, torch.as_tensor(test_indices, dtype=torch.long, device=device)] = 0.0
        result = trainer.fit(R_train, X, B, device=device)
        model.eval()
        with torch.no_grad():
            U = model.U_norm.detach().cpu()
            V = model.V_norm.detach().cpu()
        train_log = {
            "final_loss": float(result.final_loss),
            "best_epoch": int(result.best_epoch),
            "stopped_early": bool(result.stopped_early),
            "num_epochs_run": len(result.loss_history),
            "lambda_user": float(trainer.config.lambda_user),
            "lambda_item": float(trainer.config.lambda_item),
        }
    else:
        raise RuntimeError(f"未知のトレーナ型: {type(trainer)}")

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(U, args.out / "U.pt")
    torch.save(V, args.out / "V.pt")

    meta = {
        "condition": condition,
        "seed": int(args.seed),
        "config_path": str(args.config),
        "model_class": config["model_class"],
        "use_npmi": use_npmi,
        "zscore_fit_only": bool(config.get("zscore_fit_only", False)),
        "apply_tanh": apply_tanh,
        "use_l2_norm": bool(config.get("use_l2_norm", True)),
        "use_side_info": bool(config.get("use_side_info", True)),
        "encoder_mode": str(config.get("encoder_mode", "hard")),
        "weight_decay": float(config.get("weight_decay", 0.0)),
        "frobenius_lambda": float(config.get("frobenius_lambda", 0.0)),
        "inductive": True,
        "split_parquet": str(args.split_parquet),
        **split_stats,
        "n_observed_total": n_obs_before,
        "n_observed_train": int(mask_train.sum().item()),
        "n_observed_val": int(mask_val.sum().item()) if mask_val is not None else 0,
        **train_log,
    }
    with (args.out / "train_log.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info(f"[bold green]保存完了[/bold green]: {args.out}")
    logger.info(
        f"  U={tuple(U.shape)}, V={tuple(V.shape)}, "
        f"final_loss={train_log['final_loss']:.4f}, "
        f"best_epoch={train_log['best_epoch']}"
    )


if __name__ == "__main__":
    main()
