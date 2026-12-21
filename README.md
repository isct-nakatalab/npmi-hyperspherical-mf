# npmi-hyperspherical-mf

English | [日本語](README_ja.md)

Official code repository for the IEEE BigData 2026 accepted paper: *Relational Learning between Stores and Products Free from the Effects of Product Popularity and Store Scale in Retail Chains*.

- **Authors**: Yoshimi Nakaya, Kei Yoshitake, Kai Yoshida, Momoka Yoshioka, Koei Yoshimura, Koyo Yamazaki, Shiko Kiyotake, Shota Masuyama, Ken Kobayashi, and Kazuhide Nakata (Institute of Science Tokyo)
- **Conference**: IEEE International Conference on Big Data (IEEE BigData 2026)

---

## Overview

This repository provides a **hyperspherical similarity learning framework** that learns store and product embeddings from a store-product purchase matrix and side information, while reducing the effects of product popularity and store scale.

- **NPMI Transformation (Preprocessing)**: Instead of raw sales counts, we use Normalized Pointwise Mutual Information (NPMI, range `[-1, 1]`) as the target to reduce the effects of product popularity and store scale.
- **Unit L2 Norm Constraint**: We constrain the L2 norm of store and product embeddings to 1 so that their inner product matches cosine similarity (range `[-1, 1]`).
- **Side Information Constraint**: We generate embeddings through encoders from store features `X_U` and product features `X_V`. This allows the model to handle new products with no purchase history (cold-start).

### Formulation

Given a purchase matrix `R` (`m x n`), an observation mask `M` (`{0, 1}^{m x n}`), store side information `X_U` (`m x p`), and product side information `X_V` (`n x q`), we approximate the observed NPMI matrix `R_NPMI` by solving the following optimization problem:

```math
\min_{\theta, \phi} \quad \left\lVert \mathbf{M} \odot \left( \mathbf{R}_{\text{NPMI}} - f_\theta(\mathbf{X}_U) g_\phi(\mathbf{X}_V)^\top \right) \right\rVert_F^2
\qquad \text{s.t.} \quad \lVert f_\theta(\mathbf{x}_i^U) \rVert_2 = 1, \quad \lVert g_\phi(\mathbf{x}_j^V) \rVert_2 = 1
```

Each encoder `f_theta` and `g_phi` has an L2 normalization layer at the output, so all store and product embeddings lie on a unit hypersphere.

---

## Setup

Python 3.11 or later and [uv](https://docs.astral.sh/uv/) are recommended.

```bash
git clone https://github.com/isct-nakatalab/npmi-hyperspherical-mf.git
cd npmi-hyperspherical-mf
uv sync
```

Main dependencies:
- PyTorch 2 (`torch`)
- NumPy, Pandas, SciPy, scikit-learn, PyYAML, PyArrow

---

## Usage

### 1. Training

Run training by specifying a YAML config file, a preprocessed data directory, and a product split file (`data_split.parquet`).

```bash
# Train the proposed method (Full)
uv run python -m src.train_ablation \
  --config configs/m5/full.yaml \
  --seed 0 \
  --data-dir data/m5/processed \
  --split-parquet data/m5/data_split.parquet \
  --out outputs/m5/Full/seed_0
```

You can also run ablation conditions (`wo_npmi.yaml`, `wo_norm.yaml`, `wo_both.yaml`) with the same command by changing `--config`.

To train baseline models (`dropoutnet.yaml`, `content_concat.yaml`, `store_mean.yaml`), use `src.train_baseline`.

```bash
# Train a baseline model (e.g., DropoutNet)
uv run python -m src.train_baseline \
  --config configs/m5/dropoutnet.yaml \
  --seed 0 \
  --data-dir data/m5/processed \
  --split-parquet data/m5/data_split.parquet \
  --out outputs/m5/DropoutNet/seed_0
```

### 2. Evaluation

For trained checkpoints (`U.pt`, `V.pt`, etc.), compute ranking metrics (`Precision@K`, `Recall@K`, `MAP@K`, `NDCG@K`, `Personalization@K`), popularity bias metrics (`APLT`, `ARP`, `PS-Recall`, `head/tail-NDCG`), and reconstruction metrics (`R^2`, `rho_store`) all at once.

```bash
uv run python -m src.eval_unified \
  --checkpoint outputs/m5/Full/seed_0 \
  --data-dir data/m5/processed \
  --split-parquet data/m5/data_split.parquet \
  --condition Full \
  --seed 0 \
  --out results/m5/Full/seed_0
```

### 3. Main Settings (Hyperparameters)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| Store encoder | Linear map (no bias) + L2 normalization | Projects store side information `X_U` to `k` dimensions |
| Product encoder | 2-layer MLP (hidden dim 64) + L2 normalization | Projects product side information `X_V` to `k` dimensions |
| Embedding dimension `k` | `32` | Number of dimensions for store and product embeddings |
| Optimizer | Adam (learning rate `1e-3`, full-batch) | Jointly optimizes both encoders |
| Weight decay | `1e-4` | Set to `0` for `wo_norm` and `wo_both` |
| Max epochs / Early stopping | `100,000` / patience `500` | Monitors validation MSE and restores the best weights |

---

## Repository Structure

```text
npmi-hyperspherical-mf/
├── configs/                # Experiment config files (YAML)
├── data/                   # Data directory (raw / processed are in .gitignore)
├── scripts/                # Preprocessing, training, evaluation, and aggregation scripts
├── src/                    # Model, trainer, and metric implementations
│   ├── mf/                 #   Proposed method (NPMISphereModel), ablation models, and baselines
│   ├── train_ablation.py   #   Training script for proposed method and ablation conditions
│   ├── train_baseline.py   #   Training script for baselines (DropoutNet, ContentConcat, StoreMean)
│   └── eval_unified.py     #   Unified evaluation script
├── tests/                  # Unit tests
├── pyproject.toml          # Dependency definitions (uv)
├── README.md               # This file (English README)
└── README_ja.md            # Japanese README
```

---

## Dataset

### M5 Walmart (Public Dataset)

You can test and reproduce our experiments using the public dataset [M5 Forecasting - Accuracy (Kaggle)](https://www.kaggle.com/c/m5-forecasting-accuracy).

| Item | Value |
| :--- | ---: |
| Number of stores (`m`) | 10 |
| Number of products (`n`) | 3,049 |
| Observed pairs | 30,490 |
| Observation density | 1.000 |
| Store side information dim (`p`) | 13 (3-dim state one-hot + 10-dim dept/category sales share from training products) |
| Product side information dim (`q`) | 11 (7-dim dept one-hot + 3-dim category one-hot + 1-dim avg sell price) |

Place the raw data (`sales_train_evaluation.csv`, `sell_prices.csv`) in `data/m5/raw/` and run the preprocessing script to generate the matrix files (`R.csv`, `X.csv`, `B.csv`, `npmi_matrix.pt`, `mask.pt`) and the product split file (`data_split.parquet`):

```bash
uv run python scripts/preprocess_m5.py
```

If you use your own retail POS data, you can train and evaluate in the same way by preparing preprocessed files in the same format.

---

## Citation

If you use our code or ideas in your work, please cite the following paper:

```bibtex
@inproceedings{nakaya2026relational,
  author    = {Nakaya, Yoshimi and Yoshitake, Kei and Yoshida, Kai and Yoshioka, Momoka and Yoshimura, Koei and Yamazaki, Koyo and Kiyotake, Shiko and Masuyama, Shota and Kobayashi, Ken and Nakata, Kazuhide},
  title     = {Relational Learning between Stores and Products Free from the Effects of Product Popularity and Store Scale in Retail Chains},
  booktitle = {Proceedings of the 2026 IEEE International Conference on Big Data (BigData)},
  year      = {2026}
}
```

## License

This repository is released under the [MIT License](LICENSE).
