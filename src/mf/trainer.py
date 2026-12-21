"""トレーナーモジュール.

Matrix Factorization モデルの学習ループ，早期終了，学習率スケジューラを管理する．
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

import torch
import torch.nn as nn
import torch.optim as optim

from src.mf.model import MFSideInfo_norm, NPMISphereModel

ModelT = TypeVar("ModelT", bound=nn.Module)
ConfigT = TypeVar("ConfigT", bound="BaseTrainConfig")


@dataclass
class BaseTrainConfig:
    """学習設定の基底クラス."""

    seed: int | None = None
    epochs: int = 1000
    lr: float = 0.05
    optimizer_cls: Callable[..., optim.Optimizer] = optim.Adam
    optimizer_kwargs: dict[str, Any] = field(default_factory=dict)
    verbose: int = 100
    warmup_epochs: int = 0
    early_stopping_patience: int = 0
    early_stopping_delta: float = 1e-6
    lr_scheduler_patience: int = 5
    lr_scheduler_factor: float = 0.5
    lr_scheduler_min_lr: float = 1e-6
    grad_clip_norm: float = 1.0


@dataclass
class TrainResult:
    """学習結果."""

    final_loss: float
    loss_history: list[float]
    term_history: dict[str, list[float]]
    best_epoch: int
    stopped_early: bool = False
    val_loss_history: list[float] = field(default_factory=list)
    best_val_loss: float | None = None
    restored_best_weights: bool = False


class BaseTrainer(ABC, Generic[ModelT, ConfigT]):
    """トレーナーの抽象基底クラス."""

    def __init__(
        self,
        model: ModelT,
        config: ConfigT | None = None,
    ) -> None:
        """トレーナーを初期化する."""
        self.model = model
        self.config = config or self._default_config()
        self._callbacks: list[Callable[[int, dict[str, torch.Tensor]], None]] = []

    @abstractmethod
    def _default_config(self) -> ConfigT:
        """デフォルト設定を返す."""

    @abstractmethod
    def _init_term_history(self) -> dict[str, list[float]]:
        """損失項履歴の初期構造を返す."""

    @abstractmethod
    def _compute_loss(
        self, *args: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """損失を計算する."""

    def add_callback(
        self, callback: Callable[[int, dict[str, torch.Tensor]], None]
    ) -> BaseTrainer[ModelT, ConfigT]:
        """コールバック関数を追加する."""
        self._callbacks.append(callback)
        return self

    def _setup_optimizer(self) -> optim.Optimizer:
        """オプティマイザを設定する."""
        return self.config.optimizer_cls(
            self.model.parameters(),
            lr=self.config.lr,
            **self.config.optimizer_kwargs,
        )

    def _setup_scheduler(
        self, optimizer: optim.Optimizer
    ) -> optim.lr_scheduler.ReduceLROnPlateau | None:
        """学習率スケジューラを設定する."""
        if self.config.lr_scheduler_patience > 0:
            return optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=self.config.lr_scheduler_factor,
                patience=self.config.lr_scheduler_patience,
                min_lr=self.config.lr_scheduler_min_lr,
            )
        return None

    def _training_loop(
        self,
        compute_loss_fn: Callable[[], tuple[torch.Tensor, dict[str, torch.Tensor]]],
        val_loss_fn: Callable[[], float] | None = None,
        val_eval_interval: int = 1,
        restore_best_weights: bool = True,
    ) -> TrainResult:
        """学習ループを実行する.

        `val_loss_fn` が与えられた場合，early stopping / LR scheduler / best_epoch は
        すべて val_loss 基準で動作し，学習終了時に最良重みを復元する．
        """
        optimizer = self._setup_optimizer()
        scheduler = self._setup_scheduler(optimizer)

        loss_history: list[float] = []
        val_loss_history: list[float] = []
        term_history = self._init_term_history()

        use_val = val_loss_fn is not None

        best_loss = float("inf")
        best_epoch = 0
        patience_counter = 0
        stopped_early = False
        best_state: dict[str, torch.Tensor] | None = None

        warmup_epochs = self.config.warmup_epochs
        base_lr = self.config.lr

        self.model.train()
        for epoch in range(self.config.epochs):
            if warmup_epochs > 0 and epoch < warmup_epochs:
                warmup_lr = base_lr * (epoch + 1) / warmup_epochs
                for param_group in optimizer.param_groups:
                    param_group["lr"] = warmup_lr

            self.model.train()
            optimizer.zero_grad()

            total_loss, loss_details = compute_loss_fn()
            total_loss.backward()

            if self.config.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip_norm
                )

            optimizer.step()

            train_loss_value = total_loss.item()
            loss_history.append(train_loss_value)

            for name in term_history:
                if name in loss_details:
                    term_history[name].append(loss_details[name].item())

            val_loss_value: float | None = None
            if (
                use_val
                and val_loss_fn is not None
                and ((epoch + 1) % val_eval_interval == 0)
            ):
                self.model.eval()
                with torch.no_grad():
                    val_loss_value = float(val_loss_fn())
                val_loss_history.append(val_loss_value)

            if scheduler is not None and epoch >= warmup_epochs:
                metric_for_scheduler = (
                    val_loss_value if val_loss_value is not None else train_loss_value
                )
                scheduler.step(metric_for_scheduler)

            for callback in self._callbacks:
                callback(epoch, loss_details)

            if self.config.verbose > 0 and (epoch + 1) % self.config.verbose == 0:
                term_str = ", ".join(
                    f"{name}: {loss_details[name].item():.4f}" for name in loss_details
                )
                current_lr = optimizer.param_groups[0]["lr"]
                val_str = (
                    f" val_mse={val_loss_value:.6f}"
                    if val_loss_value is not None
                    else ""
                )
                print(
                    f"Epoch {epoch + 1}/{self.config.epochs} - "
                    f"Loss: {train_loss_value:.4f} ({term_str}){val_str} "
                    f"lr={current_lr:.6f}"
                )

            metric_for_best = (
                val_loss_value
                if val_loss_value is not None
                else (train_loss_value if not use_val else None)
            )
            if metric_for_best is not None:
                if metric_for_best < best_loss - self.config.early_stopping_delta:
                    best_loss = metric_for_best
                    best_epoch = epoch
                    patience_counter = 0
                    if use_val and restore_best_weights:
                        best_state = {
                            k: v.detach().clone()
                            for k, v in self.model.state_dict().items()
                        }
                else:
                    patience_counter += 1
                    if (
                        self.config.early_stopping_patience > 0
                        and patience_counter >= self.config.early_stopping_patience
                    ):
                        if self.config.verbose > 0:
                            print(
                                f"Early stopping at epoch {epoch + 1} "
                                f"(best_epoch={best_epoch + 1}, "
                                f"best_loss={best_loss:.6f})"
                            )
                        stopped_early = True
                        break

        restored = False
        if use_val and restore_best_weights and best_state is not None:
            self.model.load_state_dict(best_state)
            restored = True

        return TrainResult(
            final_loss=loss_history[-1] if loss_history else 0.0,
            loss_history=loss_history,
            term_history=term_history,
            best_epoch=best_epoch,
            stopped_early=stopped_early,
            val_loss_history=val_loss_history,
            best_val_loss=best_loss if use_val else None,
            restored_best_weights=restored,
        )


@dataclass
class MFSINormTrainConfig(BaseTrainConfig):
    """MFSideInfo_norm 用学習設定 (ソフト制約版)."""

    lambda_user: float = 0.1
    lambda_item: float = 0.1


class MFSINormTrainer(BaseTrainer[MFSideInfo_norm, MFSINormTrainConfig]):
    """MFSideInfo_norm モデルのトレーナー (ソフト制約版)."""

    def _default_config(self) -> MFSINormTrainConfig:
        """デフォルト設定を返す."""
        return MFSINormTrainConfig()

    def _init_term_history(self) -> dict[str, list[float]]:
        """損失項履歴の初期構造を返す."""
        return {
            "mf_loss": [],
            "reg_user_loss": [],
            "reg_item_loss": [],
        }

    def _compute_loss(
        self,
        R: torch.Tensor,
        X: torch.Tensor,
        B: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """損失を計算する."""
        return self.model.compute_loss(
            R,
            X,
            B,
            lambda_user=self.config.lambda_user,
            lambda_item=self.config.lambda_item,
        )

    def fit(
        self,
        R: torch.Tensor,
        X: torch.Tensor,
        B: torch.Tensor,
        device: torch.device | str | None = None,
    ) -> TrainResult:
        """モデルを学習する."""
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

        def compute_loss_fn() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return self._compute_loss(R, X, B)

        return self._training_loop(compute_loss_fn)


@dataclass
class NPMISphereTrainConfig(BaseTrainConfig):
    """NPMISphereModel 用学習設定."""

    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 200
    warmup_epochs: int = 50
    lr_scheduler_patience: int = 30


@dataclass
class NPMISphereTrainResult(TrainResult):
    """NPMISphereModel 用学習結果."""

    U: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    V: torch.Tensor = field(default_factory=lambda: torch.empty(0))


class NPMISphereTrainer(BaseTrainer[NPMISphereModel, NPMISphereTrainConfig]):
    """NPMISphereModel のトレーナー."""

    def _default_config(self) -> NPMISphereTrainConfig:
        """デフォルト設定を返す."""
        return NPMISphereTrainConfig()

    def _init_term_history(self) -> dict[str, list[float]]:
        """損失項履歴の初期構造を返す."""
        return {"mf_loss": []}

    def _compute_loss(
        self,
        R_npmi: torch.Tensor,
        X: torch.Tensor,
        B: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """損失 ||M * (R_NPMI - U V^T)||_F^2 を計算する."""
        return self.model.compute_loss(R_npmi, X, B, mask)

    def fit(
        self,
        R_npmi: torch.Tensor,
        X: torch.Tensor,
        B: torch.Tensor,
        mask: torch.Tensor,
        device: torch.device | str | None = None,
    ) -> NPMISphereTrainResult:
        """両エンコーダを同時最適化する."""
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            device = torch.device(device)

        if self.config.seed is not None:
            torch.manual_seed(self.config.seed)

        self.model.to(device)
        R_npmi = R_npmi.to(device)
        X = X.to(device)
        B = B.to(device)
        mask = mask.to(device)

        def compute_loss_fn() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return self._compute_loss(R_npmi, X, B, mask)

        base_result = self._training_loop(compute_loss_fn)

        self.model.eval()
        U = self.model.get_user_embeddings(X)
        V = self.model.get_item_embeddings(B)

        return NPMISphereTrainResult(
            final_loss=base_result.final_loss,
            loss_history=base_result.loss_history,
            term_history=base_result.term_history,
            best_epoch=base_result.best_epoch,
            stopped_early=base_result.stopped_early,
            U=U.cpu(),
            V=V.cpu(),
        )
