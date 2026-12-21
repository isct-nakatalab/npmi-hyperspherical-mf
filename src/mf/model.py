"""Matrix Factorization with Side Information モデル群.

NPMI 類似度に基づく超球面上の関係学習モデル (NPMISphereModel) および
サイド情報エンコーダを提供する．
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module, ABC):
    """埋め込みエンコーダの抽象基底クラス.

    サイド情報から埋め込みへの変換を行うエンコーダの基底クラス．
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """順伝播を実行する.

        Args:
            x: 入力テンソル

        Returns:
            変換後のテンソル
        """


class LinearEncoder(Encoder):
    """線形エンコーダ (バイアスなし).

    サイド情報を線形変換して埋め込み空間に射影する．
    """

    def __init__(self, input_dim: int, output_dim: int) -> None:
        """線形エンコーダを初期化する.

        Args:
            input_dim: 入力次元 (サイド情報の次元)
            output_dim: 出力次元 (埋め込み次元 k)
        """
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=False)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """線形変換を実行する.

        Args:
            x: 入力テンソル (batch_size, input_dim)

        Returns:
            変換後のテンソル (batch_size, output_dim)
        """
        return self.linear(x)


class MLPEncoder(Encoder):
    """多層パーセプトロンエンコーダ.

    非線形変換を用いてサイド情報を埋め込み空間に射影する．
    BatchNorm と LeakyReLU を使用して Dying ReLU を防止する．
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: list[int] | None = None,
        activation: Callable[[], nn.Module] | None = None,
        dropout: float = 0.0,
        use_batchnorm: bool = True,
    ) -> None:
        """MLP エンコーダを初期化する.

        Args:
            input_dim: 入力次元
            output_dim: 出力次元
            hidden_dims: 隠れ層の次元リスト (None の場合は [max(input_dim, output_dim)])
            activation: 活性化関数のファクトリ (None で LeakyReLU)
            dropout: ドロップアウト率
            use_batchnorm: バッチ正規化を使用するかどうか
        """
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [max(input_dim, output_dim)]

        if activation is None:

            def _default_activation() -> nn.Module:
                return nn.LeakyReLU(negative_slope=0.01)

            activation = _default_activation

        layers: list[nn.Module] = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(activation())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))
        self.mlp = nn.Sequential(*layers)

        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """MLP 変換を実行する.

        Args:
            x: 入力テンソル (batch_size, input_dim)

        Returns:
            変換後のテンソル (batch_size, output_dim)
        """
        return self.mlp(x)


class MFSideInfo_norm(nn.Module):
    """ソフトサイド情報制約付き行列分解モデル (比較用).

    定式化:
        min ||R - UV^T||_F^2 + lambda_user ||U_norm - f(X)||_F^2
                             + lambda_item ||V_norm - g(B)||_F^2
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int,
        user_side_dim: int | None = None,
        item_side_dim: int | None = None,
        user_encoder: Encoder | None = None,
        item_encoder: Encoder | None = None,
    ) -> None:
        """MFSideInfo_norm を初期化する."""
        super().__init__()

        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim

        self.U = nn.Parameter(torch.empty(n_users, embedding_dim))
        self.V = nn.Parameter(torch.empty(n_items, embedding_dim))
        self.user_log_scale = nn.Parameter(torch.zeros(n_users))
        self.item_log_scale = nn.Parameter(torch.zeros(n_items))

        nn.init.xavier_uniform_(self.U)
        nn.init.xavier_uniform_(self.V)

        if user_side_dim is not None:
            self.user_encoder: Encoder | None = (
                user_encoder
                if user_encoder is not None
                else LinearEncoder(user_side_dim, embedding_dim)
            )
        else:
            self.user_encoder = user_encoder

        if item_side_dim is not None:
            self.item_encoder: Encoder | None = (
                item_encoder
                if item_encoder is not None
                else LinearEncoder(item_side_dim, embedding_dim)
            )
        else:
            self.item_encoder = item_encoder

        if self.user_encoder is not None:
            self.add_module("user_encoder_module", self.user_encoder)
        if self.item_encoder is not None:
            self.add_module("item_encoder_module", self.item_encoder)

    @property
    def U_norm(self) -> torch.Tensor:
        """正規化された店舗埋め込み行列 U_norm (m, k)."""
        return F.normalize(self.U, p=2, dim=1)

    @property
    def V_norm(self) -> torch.Tensor:
        """正規化された商品埋め込み行列 V_norm (n, k)."""
        return F.normalize(self.V, p=2, dim=1)

    @property
    def user_scale(self) -> torch.Tensor:
        """店舗スケーリング係数 (m,)."""
        return self.user_log_scale.exp()

    @property
    def item_scale(self) -> torch.Tensor:
        """商品スケーリング係数 (n,)."""
        return self.item_log_scale.exp()

    def forward(
        self,
        user_indices: torch.Tensor | None = None,
        item_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """評価行列の予測値を計算する."""
        U_norm = self.U_norm if user_indices is None else self.U_norm[user_indices]
        V_norm = self.V_norm if item_indices is None else self.V_norm[item_indices]
        user_scale = (
            self.user_scale if user_indices is None else self.user_scale[user_indices]
        ).unsqueeze(1)
        item_scale = (
            self.item_scale if item_indices is None else self.item_scale[item_indices]
        ).unsqueeze(0)
        return (user_scale * item_scale) * (U_norm @ V_norm.T)

    def encode_user_side(self, X: torch.Tensor) -> torch.Tensor:
        """店舗サイド情報をエンコードする."""
        if self.user_encoder is None:
            raise ValueError("user_encoder が設定されていません")
        return F.normalize(self.user_encoder(X), p=2, dim=1)

    def encode_item_side(self, B: torch.Tensor) -> torch.Tensor:
        """商品サイド情報をエンコードする."""
        if self.item_encoder is None:
            raise ValueError("item_encoder が設定されていません")
        return F.normalize(self.item_encoder(B), p=2, dim=1)

    def compute_loss(
        self,
        R: torch.Tensor,
        X: torch.Tensor,
        B: torch.Tensor,
        lambda_user: float = 0.1,
        lambda_item: float = 0.1,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """損失を計算する."""
        mask = R > 0
        R_hat = self.forward()
        U_hat = self.encode_user_side(X)
        V_hat = self.encode_item_side(B)

        mf_loss = F.mse_loss(R_hat[mask], R[mask])
        reg_user_loss = F.mse_loss(self.U_norm, U_hat) / self.n_users
        reg_item_loss = F.mse_loss(self.V_norm, V_hat) / self.n_items

        total_loss = mf_loss + lambda_user * reg_user_loss + lambda_item * reg_item_loss
        loss_details = {
            "mf_loss": mf_loss.detach(),
            "reg_user_loss": reg_user_loss.detach(),
            "reg_item_loss": reg_item_loss.detach(),
        }
        return total_loss, loss_details


class NPMISphereModel(nn.Module):
    """NPMI 類似度に基づく超球面上の関係学習モデル (提案手法).

    定式化:
        min_{theta, phi} ||M * (R_NPMI - U V^T)||_F^2
        s.t. U = normalize(f_theta(X)), V = normalize(g_phi(B))

    - 店舗側: 線形射影 (バイアスなし) + L2 正規化
    - 商品側: 2 層 MLP + L2 正規化
    - 損失: マスク付き Frobenius ノルム

    Attributes:
        user_encoder: 店舗サイド情報エンコーダ (LinearEncoder)
        item_encoder: 商品サイド情報エンコーダ (MLPEncoder)
    """

    def __init__(
        self,
        user_side_dim: int,
        item_side_dim: int,
        embedding_dim: int,
        mlp_hidden_dim: int | None = None,
    ) -> None:
        """NPMISphereModel を初期化する.

        Args:
            user_side_dim: 店舗サイド情報の次元 p
            item_side_dim: 商品サイド情報の次元 q
            embedding_dim: 埋め込み次元 k
            mlp_hidden_dim: MLP の隠れ層次元 (None なら max(q, k))
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.user_encoder = LinearEncoder(user_side_dim, embedding_dim)
        if mlp_hidden_dim is None:
            mlp_hidden_dim = max(item_side_dim, embedding_dim)
        self.item_encoder = MLPEncoder(
            input_dim=item_side_dim,
            output_dim=embedding_dim,
            hidden_dims=[mlp_hidden_dim],
        )

    def forward(
        self,
        X: torch.Tensor,
        B: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """フォワードパス: L2 正規化済み埋め込み (U, V) を返す.

        Args:
            X: 店舗サイド情報行列 (m, p)
            B: 商品サイド情報行列 (n, q)

        Returns:
            (U, V): L2 正規化済み埋め込み行列 (m, k) および (n, k)
        """
        U = F.normalize(self.user_encoder(X), p=2, dim=1)
        V = F.normalize(self.item_encoder(B), p=2, dim=1)
        return U, V

    def predict(self, X: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """NPMI の予測行列 R_hat = U V^T を計算する.

        Args:
            X: 店舗サイド情報行列 (m, p)
            B: 商品サイド情報行列 (n, q)

        Returns:
            予測 NPMI 行列 (m, n)，各エントリはコサイン類似度に一致
        """
        U, V = self.forward(X, B)
        return U @ V.T

    def compute_loss(
        self,
        R_npmi: torch.Tensor,
        X: torch.Tensor,
        B: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """損失 ||M * (R_NPMI - U V^T)||_F^2 を計算する.

        Args:
            R_npmi: NPMI 行列 (m, n)
            X: 店舗サイド情報行列 (m, p)
            B: 商品サイド情報行列 (n, q)
            mask: 観測マスク (m, n)，bool または {0, 1}

        Returns:
            (total_loss, {"mf_loss": ...})
        """
        U, V = self.forward(X, B)
        R_hat = U @ V.T
        diff = mask * (R_npmi - R_hat)
        mf_loss = (diff**2).sum()
        return mf_loss, {"mf_loss": mf_loss.detach()}

    def get_user_embeddings(self, X: torch.Tensor) -> torch.Tensor:
        """帰納的に店舗埋め込みを生成する."""
        with torch.no_grad():
            return F.normalize(self.user_encoder(X), p=2, dim=1)

    def get_item_embeddings(self, B: torch.Tensor) -> torch.Tensor:
        """帰納的に商品埋め込みを生成する."""
        with torch.no_grad():
            return F.normalize(self.item_encoder(B), p=2, dim=1)
