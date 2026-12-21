"""ContentConcat ベースライン (inductive cold-start 用).

店舗サイド情報 x_i と商品サイド情報 b_j を結合して MLP で直接 NPMI を回帰する．
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ContentConcatConfig:
    """ContentConcat の学習設定."""

    hidden_dims: tuple[int, ...] = (256, 128)
    dropout: float = 0.1
    epochs: int = 500
    batch_size: int = 4096
    lr: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    warmup_epochs: int = 10
    early_stopping_patience: int = 30
    lr_scheduler_patience: int = 0
    lr_scheduler_factor: float = 0.5
    lr_scheduler_min_lr: float = 1e-6
    verbose: int = 50
    seed: int = 0


class ContentConcatModel(nn.Module):
    """concat(x_i, b_j) からスカラーを予測する MLP."""

    def __init__(
        self,
        user_side_dim: int,
        item_side_dim: int,
        hidden_dims: tuple[int, ...] = (256, 128),
        dropout: float = 0.1,
    ) -> None:
        """ContentConcatModel を初期化する."""
        super().__init__()
        self.user_side_dim = user_side_dim
        self.item_side_dim = item_side_dim

        in_dim = user_side_dim + item_side_dim
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev, h),
                    nn.LeakyReLU(negative_slope=0.01, inplace=True),
                    nn.Dropout(dropout),
                ]
            )
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.mlp = nn.Sequential(*layers)

        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        x_user: torch.Tensor,
        b_item: torch.Tensor,
    ) -> torch.Tensor:
        """(i, j) ペアについて concat -> MLP -> scalar を返す."""
        z = torch.cat([x_user, b_item], dim=-1)
        return self.mlp(z).squeeze(-1)

    @torch.no_grad()
    def predict_full(
        self,
        x_user: torch.Tensor,
        b_item: torch.Tensor,
        *,
        chunk_items: int = 512,
    ) -> torch.Tensor:
        """全 (m, n) ペアの予測スコアを返す."""
        m = x_user.shape[0]
        n = b_item.shape[0]
        scores = torch.empty(m, n, dtype=torch.float32, device=x_user.device)
        self.eval()
        for start in range(0, n, chunk_items):
            end = min(start + chunk_items, n)
            x_exp = x_user.unsqueeze(1).expand(m, end - start, -1)
            b_exp = b_item[start:end].unsqueeze(0).expand(m, end - start, -1)
            z = torch.cat([x_exp, b_exp], dim=-1).reshape(
                -1, x_exp.shape[-1] + b_exp.shape[-1]
            )
            preds = self.mlp(z).reshape(m, end - start)
            scores[:, start:end] = preds
        return scores

    @torch.no_grad()
    def predict_columns(
        self,
        x_user: torch.Tensor,
        b_item_cols: torch.Tensor,
        *,
        chunk_items: int = 512,
    ) -> torch.Tensor:
        """指定列の (m, |cols|) 予測スコアを返す."""
        return self.predict_full(x_user, b_item_cols, chunk_items=chunk_items)


def _compute_val_mse(
    model: ContentConcatModel,
    r: torch.Tensor,
    val_mask_float: torch.Tensor,
    x_user: torch.Tensor,
    x_item: torch.Tensor,
    val_cols: torch.Tensor,
) -> float:
    """val 列に対する MSE を計算する."""
    model.eval()
    b_val = x_item[val_cols]
    scores_val = model.predict_columns(x_user, b_val)
    val_mask_cols = val_mask_float[:, val_cols]
    r_val_cols = r[:, val_cols]
    sq_err = (scores_val - r_val_cols) ** 2 * val_mask_cols
    denom = val_mask_cols.sum().clamp(min=1.0)
    return float((sq_err.sum() / denom).item())


def fit_content_concat(
    model: ContentConcatModel,
    r: torch.Tensor,
    mask: torch.Tensor,
    x_user: torch.Tensor,
    x_item: torch.Tensor,
    config: ContentConcatConfig,
    device: torch.device,
    val_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """観測エントリのみでミニバッチ学習する."""
    mask_bool = mask.bool() if mask.dtype != torch.bool else mask
    rows, cols = torch.nonzero(mask_bool, as_tuple=True)
    targets = r[rows, cols].to(device)
    rows = rows.to(device)
    cols = cols.to(device)
    n_obs = rows.numel()
    if n_obs == 0:
        raise ValueError("mask が全て False のため学習対象エントリがありません")

    x_user = x_user.to(device)
    x_item = x_item.to(device)
    r = r.to(device)
    model.to(device)

    val_mask_float: torch.Tensor | None = None
    val_cols: torch.Tensor | None = None
    use_val = False
    if val_mask is not None:
        val_mask_bool = val_mask.bool() if val_mask.dtype != torch.bool else val_mask
        val_mask_bool = val_mask_bool.to(device)
        val_mask_float = val_mask_bool.to(r.dtype)
        col_any = val_mask_bool.any(dim=0)
        val_cols = torch.nonzero(col_any, as_tuple=False).squeeze(-1).to(device)
        use_val = val_cols.numel() > 0
        if not use_val:
            val_mask_float = None
            val_cols = None

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )

    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None
    if config.lr_scheduler_patience > 0:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=config.lr_scheduler_factor,
            patience=config.lr_scheduler_patience,
            min_lr=config.lr_scheduler_min_lr,
        )

    train_history: list[float] = []
    val_history: list[float] = []
    best_metric = float("inf")
    best_epoch = 0
    patience = 0
    stopped_early = False
    best_state: dict[str, torch.Tensor] | None = None
    generator = torch.Generator(device="cpu").manual_seed(config.seed)

    for epoch in range(config.epochs):
        if config.warmup_epochs > 0 and epoch < config.warmup_epochs:
            warmup_lr = config.lr * (epoch + 1) / config.warmup_epochs
            for param_group in optimizer.param_groups:
                param_group["lr"] = warmup_lr

        perm = torch.randperm(n_obs, generator=generator)
        epoch_loss = 0.0
        n_batches = 0
        model.train()
        for start in range(0, n_obs, config.batch_size):
            batch_idx = perm[start : start + config.batch_size].to(device)
            r_ids = rows[batch_idx]
            c_ids = cols[batch_idx]
            x_batch = x_user[r_ids]
            b_batch = x_item[c_ids]
            t_batch = targets[batch_idx]

            optimizer.zero_grad()
            preds = model(x_batch, b_batch)
            loss = F.mse_loss(preds, t_batch)
            loss.backward()
            if config.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        train_history.append(avg_loss)

        val_loss_value: float | None = None
        if use_val and val_mask_float is not None and val_cols is not None:
            val_loss_value = _compute_val_mse(
                model, r, val_mask_float, x_user, x_item, val_cols
            )
            val_history.append(val_loss_value)

        if scheduler is not None and epoch >= config.warmup_epochs:
            metric_for_scheduler = (
                val_loss_value if val_loss_value is not None else avg_loss
            )
            scheduler.step(metric_for_scheduler)

        if config.verbose > 0 and (epoch + 1) % config.verbose == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            val_str = (
                f" val_mse={val_loss_value:.6f}" if val_loss_value is not None else ""
            )
            print(
                f"Epoch {epoch + 1}/{config.epochs} - "
                f"mse={avg_loss:.5f}{val_str} lr={current_lr:.6f}"
            )

        metric_for_best = val_loss_value if val_loss_value is not None else avg_loss
        if metric_for_best + 1e-6 < best_metric:
            best_metric = metric_for_best
            best_epoch = epoch
            patience = 0
            if use_val:
                best_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
        else:
            patience += 1
            if (
                config.early_stopping_patience > 0
                and patience >= config.early_stopping_patience
            ):
                if config.verbose > 0:
                    print(f"Early stopping at epoch {epoch + 1}")
                stopped_early = True
                break

    restored = False
    if use_val and best_state is not None:
        model.load_state_dict(best_state)
        restored = True

    return {
        "train_loss_history": train_history,
        "val_loss_history": val_history,
        "best_epoch": best_epoch,
        "best_val_loss": best_metric if use_val else None,
        "stopped_early": stopped_early,
        "restored_best_weights": restored,
    }
