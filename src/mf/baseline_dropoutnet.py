"""DropoutNet ベースライン.

Volkovs et al. (2017) "DropoutNet: Addressing Cold Start in Recommender Systems"
に準拠した最小実装．CF 埋め込みと Content 埋め込みを dropout で混合し，
コールドスタート耐性を持たせる．
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass
class DropoutNetConfig:
    """DropoutNet の学習設定."""

    embedding_dim: int = 32
    hidden_dim: int = 128
    dropout_rate: float = 0.5
    epochs: int = 500
    lr: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    warmup_epochs: int = 20
    early_stopping_patience: int = 50
    lr_scheduler_patience: int = 0
    lr_scheduler_factor: float = 0.5
    lr_scheduler_min_lr: float = 1e-6
    verbose: int = 50
    seed: int = 0


class _ContentBranch(nn.Module):
    """サイド情報から潜在空間への MLP ブランチ."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        """サイド情報エンコーダを初期化する."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """サイド情報 x を潜在ベクトルに変換する."""
        return self.net(x)


class DropoutNetBaseline(nn.Module):
    """DropoutNet 実装 (inductive cold-start 対応)."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        user_side_dim: int,
        item_side_dim: int,
        config: DropoutNetConfig,
    ) -> None:
        """DropoutNet を初期化する."""
        super().__init__()
        self.cfg = config

        self.U_cf = nn.Parameter(torch.empty(n_users, config.embedding_dim))
        self.V_cf = nn.Parameter(torch.empty(n_items, config.embedding_dim))
        nn.init.xavier_uniform_(self.U_cf)
        nn.init.xavier_uniform_(self.V_cf)

        self.user_branch = _ContentBranch(
            user_side_dim, config.hidden_dim, config.embedding_dim
        )
        self.item_branch = _ContentBranch(
            item_side_dim, config.hidden_dim, config.embedding_dim
        )
        self.dropout = nn.Dropout(p=config.dropout_rate)

    def pretrain_cf(
        self, r: torch.Tensor, mask: torch.Tensor, epochs: int = 200
    ) -> None:
        """CF 潜在を Vanilla MF 相当で事前学習する."""
        opt = torch.optim.Adam(
            [self.U_cf, self.V_cf],
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )
        for _ in range(epochs):
            opt.zero_grad()
            r_hat = self.U_cf @ self.V_cf.T
            loss = ((r_hat - r) ** 2 * mask).sum() / mask.sum().clamp(min=1.0)
            loss.backward()
            opt.step()

    def _compute_hybrid_full(
        self, x_user: torch.Tensor, x_item: torch.Tensor, *, training: bool
    ) -> torch.Tensor:
        """学習 / 評価時の hybrid 予測 (m, n) を返す."""
        u_cf = self.U_cf.detach()
        v_cf = self.V_cf.detach()
        if training:
            u_cf_mix = self.dropout(u_cf)
            v_cf_mix = self.dropout(v_cf)
        else:
            u_cf_mix = u_cf
            v_cf_mix = v_cf
        u_content = self.user_branch(x_user)
        v_content = self.item_branch(x_item)
        u_hybrid = 0.5 * (u_cf_mix + u_content)
        v_hybrid = 0.5 * (v_cf_mix + v_content)
        return u_hybrid @ v_hybrid.T

    def fit(
        self,
        r: torch.Tensor,
        mask: torch.Tensor,
        x_user: torch.Tensor,
        x_item: torch.Tensor,
        val_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """本体の DropoutNet を学習する."""
        self.pretrain_cf(r, mask, epochs=max(1, self.cfg.warmup_epochs))
        params = list(self.user_branch.parameters()) + list(
            self.item_branch.parameters()
        )
        opt = torch.optim.Adam(
            params, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )

        use_val = val_mask is not None
        if val_mask is not None:
            val_mask_float: torch.Tensor | None = val_mask.to(r.dtype)
            val_mask_sum: torch.Tensor | None = val_mask_float.sum().clamp(min=1.0)
        else:
            val_mask_float = None
            val_mask_sum = None

        scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None
        if self.cfg.lr_scheduler_patience > 0:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt,
                mode="min",
                factor=self.cfg.lr_scheduler_factor,
                patience=self.cfg.lr_scheduler_patience,
                min_lr=self.cfg.lr_scheduler_min_lr,
            )

        best_metric = float("inf")
        best_epoch = 0
        patience = 0
        stopped_early = False
        train_history: list[float] = []
        val_history: list[float] = []
        best_state: dict[str, torch.Tensor] | None = None

        mask_sum = mask.sum().clamp(min=1.0)

        for epoch in range(self.cfg.epochs):
            self.train()
            opt.zero_grad()
            r_hat = self._compute_hybrid_full(x_user, x_item, training=True)
            train_loss = ((r_hat - r) ** 2 * mask).sum() / mask_sum
            train_loss.backward()
            nn.utils.clip_grad_norm_(params, self.cfg.grad_clip_norm)
            opt.step()
            train_history.append(float(train_loss.item()))

            val_loss_value: float | None = None
            if use_val and val_mask_float is not None and val_mask_sum is not None:
                self.eval()
                with torch.no_grad():
                    r_hat_eval = self._compute_hybrid_full(
                        x_user, x_item, training=False
                    )
                    val_loss_tensor = (
                        (r_hat_eval - r) ** 2 * val_mask_float
                    ).sum() / val_mask_sum
                    val_loss_value = float(val_loss_tensor.item())
                val_history.append(val_loss_value)

            if scheduler is not None and epoch >= self.cfg.warmup_epochs:
                metric_for_scheduler = (
                    val_loss_value if val_loss_value is not None else train_history[-1]
                )
                scheduler.step(metric_for_scheduler)

            metric_for_best = (
                val_loss_value if val_loss_value is not None else train_history[-1]
            )
            if metric_for_best + 1e-6 < best_metric:
                best_metric = metric_for_best
                best_epoch = epoch
                patience = 0
                if use_val:
                    best_state = {
                        k: v.detach().clone() for k, v in self.state_dict().items()
                    }
            else:
                patience += 1
                if (
                    self.cfg.early_stopping_patience > 0
                    and patience >= self.cfg.early_stopping_patience
                ):
                    stopped_early = True
                    break

            if self.cfg.verbose > 0 and (epoch + 1) % self.cfg.verbose == 0:
                lr_now = opt.param_groups[0]["lr"]
                val_str = (
                    f" val={val_loss_value:.6f}" if val_loss_value is not None else ""
                )
                print(
                    f"Epoch {epoch + 1}/{self.cfg.epochs} - "
                    f"train={train_history[-1]:.6f}{val_str} lr={lr_now:.6f}"
                )

        restored = False
        if use_val and best_state is not None:
            self.load_state_dict(best_state)
            restored = True

        return {
            "train_loss_history": train_history,
            "val_loss_history": val_history,
            "best_epoch": best_epoch,
            "best_val_loss": best_metric if use_val else None,
            "stopped_early": stopped_early,
            "restored_best_weights": restored,
        }

    def extract_uv(
        self, x_user: torch.Tensor, x_item: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """評価用 U, V を取得する (content branch の出力)."""
        with torch.no_grad():
            u = self.user_branch(x_user).detach()
            v = self.item_branch(x_item).detach()
        return u, v
