"""ベースラインモデル (NMF, VanillaMF)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import NMF


class NMFBaseline:
    """Non-negative Matrix Factorization ベースライン.

    scikit-learn の NMF を使用して行列分解を行う．
    NPMI 値を非負へシフトして NMF を適用し，結果を元のスケールに戻す．
    """

    def __init__(
        self,
        n_components: int = 32,
        max_iter: int = 500,
        init: str | None = None,
        random_state: int | None = None,
    ) -> None:
        """NMFBaseline を初期化する."""
        self.n_components = n_components
        self.max_iter = max_iter
        self._init = init
        self._random_state = random_state
        self.model: NMF | None = None
        self.W: np.ndarray | None = None
        self.H: np.ndarray | None = None
        self._shift = 1.0

    def _create_model(self, n_samples: int, n_features: int) -> NMF:
        """データサイズに応じた NMF モデルを作成する."""
        if self._init is not None:
            init = self._init
        elif self.n_components <= min(n_samples, n_features):
            init = "nndsvda"
        else:
            init = "random"

        return NMF(
            n_components=self.n_components,
            init=init,
            max_iter=self.max_iter,
            random_state=self._random_state,
        )

    def fit(self, R: np.ndarray) -> NMFBaseline:
        """行列 R を分解して W, H を学習する."""
        R_shifted = np.clip(R + self._shift, 0, None)
        n_samples, n_features = R_shifted.shape
        self.model = self._create_model(n_samples, n_features)
        self.W = self.model.fit_transform(R_shifted)
        self.H = self.model.components_
        return self

    def predict(self) -> np.ndarray:
        """再構成行列を計算する."""
        if self.W is None or self.H is None:
            raise ValueError("fit() を先に実行してください")
        return (self.W @ self.H) - self._shift


class VanillaMF(nn.Module):
    """サイド情報なしの通常 Matrix Factorization."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int,
    ) -> None:
        """VanillaMF を初期化する."""
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim

        self.U = nn.Parameter(torch.empty(n_users, embedding_dim))
        self.V = nn.Parameter(torch.empty(n_items, embedding_dim))

        nn.init.xavier_uniform_(self.U)
        nn.init.xavier_uniform_(self.V)

    def forward(
        self,
        user_indices: torch.Tensor | None = None,
        item_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """予測評価行列を計算する."""
        U = self.U if user_indices is None else self.U[user_indices]
        V = self.V if item_indices is None else self.V[item_indices]
        return U @ V.T

    def compute_loss(
        self,
        R: torch.Tensor,
        mask: torch.Tensor | None = None,
        lambda_reg: float = 0.01,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """損失を計算する."""
        if mask is None:
            mask = R != 0

        R_hat = self.forward()
        mf_loss = nn.functional.mse_loss(R_hat[mask], R[mask])

        reg_loss = torch.norm(self.U, p="fro") ** 2 + torch.norm(self.V, p="fro") ** 2
        reg_loss = reg_loss / (self.n_users + self.n_items)

        total_loss = mf_loss + lambda_reg * reg_loss
        loss_details = {
            "mf_loss": mf_loss.detach(),
            "reg_loss": reg_loss.detach(),
        }
        return total_loss, loss_details

    def get_user_embeddings(self) -> torch.Tensor:
        """店舗埋め込みを取得する."""
        return self.U.detach()

    def get_item_embeddings(self) -> torch.Tensor:
        """商品埋め込みを取得する."""
        return self.V.detach()
