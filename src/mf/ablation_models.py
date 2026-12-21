"""Ablation 実験用のモデル群.

提供するクラス:
    - VanillaMFFree: サイド情報を使わない自由パラメータ版 MF (w/o Side Info 用)
    - NPMISphereModelFlex: L2 正規化の有無を切替可能な NPMISphereModel 派生
      (w/o Norm / w/o Both 条件用)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.mf.model import LinearEncoder, MLPEncoder


class VanillaMFFree(nn.Module):
    """サイド情報を使わない自由パラメータ版 MF (w/o Side Info 条件用).

    U, V をサイド情報から生成せずに直接 `nn.Parameter` として最適化する．
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int,
        use_l2_norm: bool = True,
        frobenius_lambda: float = 0.0,
    ) -> None:
        """VanillaMFFree を初期化する.

        Args:
            n_users: 店舗数 m
            n_items: 商品数 n
            embedding_dim: 埋め込み次元 k
            use_l2_norm: True なら L2 正規化を適用
            frobenius_lambda: Frobenius 正則化係数 lambda
        """
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.use_l2_norm = use_l2_norm
        self.frobenius_lambda = float(frobenius_lambda)

        self.U_raw = nn.Parameter(torch.empty(n_users, embedding_dim))
        self.V_raw = nn.Parameter(torch.empty(n_items, embedding_dim))

        nn.init.xavier_uniform_(self.U_raw)
        nn.init.xavier_uniform_(self.V_raw)

    def _apply_norm(self, x: torch.Tensor) -> torch.Tensor:
        """必要なら行ごとに L2 正規化する."""
        if self.use_l2_norm:
            return F.normalize(x, p=2, dim=1)
        return x

    def forward(
        self,
        X: torch.Tensor | None = None,
        B: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """ノルム正規化を適用した (U, V) を返す."""
        del X, B
        U = self._apply_norm(self.U_raw)
        V = self._apply_norm(self.V_raw)
        return U, V

    def compute_loss(
        self,
        R: torch.Tensor,
        X: torch.Tensor,
        B: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """マスク付き Frobenius 損失を計算する."""
        del X, B
        U, V = self.forward()
        R_hat = U @ V.T
        diff = mask * (R - R_hat)
        mf_loss = (diff**2).sum()
        if self.frobenius_lambda > 0.0:
            frob_loss = self.frobenius_lambda * ((U**2).sum() + (V**2).sum())
            total_loss = mf_loss + frob_loss
            return total_loss, {
                "mf_loss": mf_loss.detach(),
                "frob_loss": frob_loss.detach(),
            }
        return mf_loss, {"mf_loss": mf_loss.detach()}

    def get_user_embeddings(self, X: torch.Tensor | None = None) -> torch.Tensor:
        """店舗埋め込みを返す."""
        del X
        with torch.no_grad():
            U, _ = self.forward()
            return U

    def get_item_embeddings(self, B: torch.Tensor | None = None) -> torch.Tensor:
        """商品埋め込みを返す."""
        del B
        with torch.no_grad():
            _, V = self.forward()
            return V


class NPMISphereModelFlex(nn.Module):
    """L2 正規化を任意で無効化できる NPMISphereModel 派生 (w/o Norm / w/o Both 用).

    `use_l2_norm=False` のとき，単位球面制約の代替として Frobenius 正則化
    `frobenius_lambda * (||U||_F^2 + ||V||_F^2)` を損失に加算できる．
    """

    def __init__(
        self,
        user_side_dim: int,
        item_side_dim: int,
        embedding_dim: int,
        mlp_hidden_dim: int | None = None,
        use_l2_norm: bool = True,
        frobenius_lambda: float = 0.0,
    ) -> None:
        """NPMISphereModelFlex を初期化する.

        Args:
            user_side_dim: 店舗サイド情報次元 p
            item_side_dim: 商品サイド情報次元 q
            embedding_dim: 埋め込み次元 k
            mlp_hidden_dim: MLP の隠れ次元 (None なら max(q, k))
            use_l2_norm: False の場合 L2 正規化を適用しない
            frobenius_lambda: Frobenius 正則化係数 lambda
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.use_l2_norm = use_l2_norm
        self.frobenius_lambda = float(frobenius_lambda)

        self.user_encoder = LinearEncoder(user_side_dim, embedding_dim)
        if mlp_hidden_dim is None:
            mlp_hidden_dim = max(item_side_dim, embedding_dim)
        self.item_encoder = MLPEncoder(
            input_dim=item_side_dim,
            output_dim=embedding_dim,
            hidden_dims=[mlp_hidden_dim],
        )

    def _maybe_normalize(self, x: torch.Tensor) -> torch.Tensor:
        """L2 正規化を条件付きで適用する."""
        if self.use_l2_norm:
            return F.normalize(x, p=2, dim=1)
        return x

    def forward(
        self,
        X: torch.Tensor,
        B: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(U, V) を返す."""
        U = self._maybe_normalize(self.user_encoder(X))
        V = self._maybe_normalize(self.item_encoder(B))
        return U, V

    def compute_loss(
        self,
        R: torch.Tensor,
        X: torch.Tensor,
        B: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """マスク付き Frobenius 損失を計算する."""
        U, V = self.forward(X, B)
        R_hat = U @ V.T
        diff = mask * (R - R_hat)
        mf_loss = (diff**2).sum()
        if self.frobenius_lambda > 0.0:
            frob_loss = self.frobenius_lambda * ((U**2).sum() + (V**2).sum())
            total_loss = mf_loss + frob_loss
            return total_loss, {
                "mf_loss": mf_loss.detach(),
                "frob_loss": frob_loss.detach(),
            }
        return mf_loss, {"mf_loss": mf_loss.detach()}

    def get_user_embeddings(self, X: torch.Tensor) -> torch.Tensor:
        """帰納的に店舗埋め込みを生成する."""
        with torch.no_grad():
            return self._maybe_normalize(self.user_encoder(X))

    def get_item_embeddings(self, B: torch.Tensor) -> torch.Tensor:
        """帰納的に商品埋め込みを生成する."""
        with torch.no_grad():
            return self._maybe_normalize(self.item_encoder(B))
