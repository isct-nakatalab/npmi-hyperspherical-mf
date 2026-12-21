"""Matrix Factorization with Side Information パッケージ."""

from src.mf.ablation_models import NPMISphereModelFlex, VanillaMFFree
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
from src.mf.model import (
    Encoder,
    LinearEncoder,
    MFSideInfo_norm,
    MLPEncoder,
    NPMISphereModel,
)
from src.mf.trainer import (
    BaseTrainConfig,
    BaseTrainer,
    MFSINormTrainConfig,
    MFSINormTrainer,
    NPMISphereTrainConfig,
    NPMISphereTrainer,
    NPMISphereTrainResult,
    TrainResult,
)

__all__ = [
    # モデル
    "Encoder",
    "LinearEncoder",
    "MLPEncoder",
    "NPMISphereModel",
    "NPMISphereModelFlex",
    "VanillaMFFree",
    "MFSideInfo_norm",
    # ベースライン
    "NMFBaseline",
    "VanillaMF",
    "DropoutNetConfig",
    "DropoutNetBaseline",
    "ContentConcatConfig",
    "ContentConcatModel",
    "fit_content_concat",
    # トレーナー
    "BaseTrainConfig",
    "BaseTrainer",
    "TrainResult",
    "NPMISphereTrainConfig",
    "NPMISphereTrainResult",
    "NPMISphereTrainer",
    "MFSINormTrainConfig",
    "MFSINormTrainer",
    # 分割ユーティリティ
    "load_split_indices",
    "load_fold_indices",
    "build_column_mask",
    "apply_inductive_mask",
    "summarize_split",
]
