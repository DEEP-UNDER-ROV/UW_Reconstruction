#!/usr/bin/env bash
# usage: scripts/freeze_envs.sh <env> [<env> ...]   writes envs/<env>.lock.yaml and envs/<env>.pip.txt
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MAMBA=${MAMBA:-micromamba}
[[ $# -ge 1 ]] || { sed -n '2p' "$0"; exit 1; }
for ENV in "$@"; do
    "$MAMBA" env export -n "$ENV" > "$HERE/envs/$ENV.lock.yaml"
    "$MAMBA" run -n "$ENV" python -m pip freeze --exclude-editable > "$HERE/envs/$ENV.pip.txt"
    "$MAMBA" run -n "$ENV" python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)" \
        > "$HERE/envs/$ENV.torch.txt" 2>/dev/null || true
    echo "froze $ENV"
done
