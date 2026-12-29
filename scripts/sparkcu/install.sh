#!/usr/bin/env bash
# Build spark.cu at the commit we tested and fetch its EAGLE-3 drafter (about 210 MB). Needs CUDA 13 (nvcc), g++, git, and the `hf` CLI.
#   SPARKCU_HOME=~/sparkcu ./scripts/sparkcu/install.sh
set -euo pipefail
R=${SPARKCU_HOME:-$HOME/sparkcu}; C=02f1c43a32ca86bedbc4334efa3c0208f4fbe0cd  # v12.0.1
export PATH=${CUDA_BIN:-/usr/local/cuda-13.0/bin}:$PATH
mkdir -p "$R/models" "$R/logs"
[ -d "$R/src/.git" ] || git clone https://github.com/andginja/spark.cu.git "$R/src"
git -C "$R/src" checkout -q "$C"
make -C "$R/src" -j"${JOBS:-2}"          # low JOBS on purpose: if a model is already serving, a big parallel build can run the Spark out of memory
hf download andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap eagle3_v10_crown.safetensors --revision e325da65 --local-dir "$R/models"
echo "760af9a92dc1ac49bbf34ac25b2d731f22c55d23125049b877b6d2e655bd19d3  $R/models/eagle3_v10_crown.safetensors" | sha256sum -c
echo "done. Next: MODEL_DIR=/path/to/weights ./scripts/sparkcu/start.sh"
