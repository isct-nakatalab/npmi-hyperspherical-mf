#!/usr/bin/env bash
# M5 Walmart データセットに対する単発学習・評価ランナー
#
# Usage:
#   bash scripts/run_m5.sh <condition> <seed>
#     condition: full | wo_npmi | wo_norm | wo_both
#              | dropoutnet | content_concat | store_mean
#     seed     : 0..9

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: bash scripts/run_m5.sh <condition> <seed>" >&2
    exit 1
fi

CONDITION_KEY="$1"
SEED="$2"

case "${CONDITION_KEY}" in
    full)            CONDITION_LABEL="Full" ;;
    wo_npmi)         CONDITION_LABEL="wo_npmi" ;;
    wo_norm)         CONDITION_LABEL="wo_norm" ;;
    wo_both)         CONDITION_LABEL="wo_both" ;;
    dropoutnet)      CONDITION_LABEL="DropoutNet" ;;
    content_concat)  CONDITION_LABEL="ContentConcat" ;;
    store_mean)      CONDITION_LABEL="StoreMean" ;;
    *)
        echo "ERROR: 未知の condition '${CONDITION_KEY}'" >&2
        exit 1
        ;;
esac

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

CFG="configs/m5/${CONDITION_KEY}.yaml"
DATA_DIR="data/m5/processed"
SPLIT_PARQUET="data/m5/data_split.parquet"
CKPT_DIR="outputs/m5/${CONDITION_LABEL}/seed_${SEED}"
METRICS_DIR="results/m5/${CONDITION_LABEL}/seed_${SEED}"

if [[ "${CONDITION_KEY}" == "full" || "${CONDITION_KEY}" =~ ^wo_ ]]; then
    uv run python -m src.train_ablation \
        --config "${CFG}" \
        --seed "${SEED}" \
        --data-dir "${DATA_DIR}" \
        --split-parquet "${SPLIT_PARQUET}" \
        --out "${CKPT_DIR}"
else
    uv run python -m src.train_baseline \
        --config "${CFG}" \
        --seed "${SEED}" \
        --data-dir "${DATA_DIR}" \
        --split-parquet "${SPLIT_PARQUET}" \
        --out "${CKPT_DIR}"
fi

EXTRA_EVAL_ARGS=()
if [[ "${CONDITION_KEY}" == "store_mean" ]]; then
    EXTRA_EVAL_ARGS=(--tie-break-seed "${SEED}")
fi

uv run python -m src.eval_unified \
    --checkpoint "${CKPT_DIR}" \
    --data-dir "${DATA_DIR}" \
    --split-parquet "${SPLIT_PARQUET}" \
    --condition "${CONDITION_LABEL}" \
    --seed "${SEED}" \
    --out "${METRICS_DIR}" \
    "${EXTRA_EVAL_ARGS[@]}"
