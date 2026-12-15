#!/usr/bin/env bash
# Phase 0 regression run: T2-Splat on d5 _cc, the 20.64 dB reference. Needs config/machine.yaml.
# usage: scripts/reproduce_t2splat_d5.sh [gpu]
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GPU=${1:-0}
cd "$HERE"

param() { PYTHONPATH=core python -m uwrecon_core.params_main --param_dir config \
    --config_file machine.yaml datasets/d5_dermaga.yaml methods/t2splat.yaml experiments/m0_baselines.yaml --flat \
    | sed -n "s|^$1: ||p"; }

DATA_ROOT=$(param machine.data_root)
RUNS_ROOT=$(param machine.runs_root)
ENV_NAME=$(param machine.envs.t2splat)
MAMBA=$(param machine.micromamba)
PRESET=$(param method.upstream.dataset_preset)
UPSTREAM_CONFIG=$(param method.upstream.config)
SCENE=$(param method.upstream.scene)
RUN_DIR="$RUNS_ROOT/d5_dermaga/t2splat/m0_baselines/$(date +%Y%m%d-%H%M%S)"

mkdir -p "$RUN_DIR"
PYTHONPATH=core python -m uwrecon_core.params_main --param_dir config \
    --config_file machine.yaml datasets/d5_dermaga.yaml methods/t2splat.yaml experiments/m0_baselines.yaml \
    --output "$RUN_DIR/params_resolved.yaml"
git rev-parse HEAD > "$RUN_DIR/workspace_rev.txt" 2>/dev/null || true
git -C backends/t2splat/upstream rev-parse HEAD > "$RUN_DIR/backend_rev.txt"

cd backends/t2splat/upstream
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"$MAMBA" run -n "$ENV_NAME" bash -c "source scripts/env.sh && python scripts/run_pipeline.py \
    --dataset $PRESET --config $UPSTREAM_CONFIG --scenes $SCENE --gpu $GPU \
    --data-root $DATA_ROOT --output-root $RUN_DIR" 2>&1 | tee "$RUN_DIR/train.log"
echo "run dir: $RUN_DIR"
echo "compare with experiment.reference.t2splat.d5_dermaga in config/experiments/m0_baselines.yaml"
