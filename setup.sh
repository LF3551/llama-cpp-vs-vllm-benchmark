#!/usr/bin/env bash
# Run once on a fresh GPU machine with the CUDA toolkit (nvcc), git, cmake and curl.
set -euo pipefail
cd "$(dirname "$0")"
command -v nvcc >/dev/null || { echo "nvcc not found: pick an image with the CUDA toolkit"; exit 1; }
command -v cmake >/dev/null || { echo "cmake not found"; exit 1; }
free_gb=$(df -Pk . | awk 'NR==2 {print int($4/1048576)}')
[ "$free_gb" -ge 130 ] || { echo "need 130 GB free, have ${free_gb}"; exit 1; }

command -v uv >/dev/null || pip install -q uv
[ -d .venv ] || uv venv --python 3.12
# vLLM 0.35.0 does not know this model, so this takes a wheel built from one fixed commit of main.
# That wheel needs torch 2.14 and torchaudio 2.11.1, which exist for CUDA 13.2 (driver 580 or newer).
uv pip install -p .venv -U --prerelease=allow vllm huggingface_hub pyarrow ninja \
  --torch-backend=cu132 --extra-index-url "https://wheels.vllm.ai/${VLLM_COMMIT:-f44aa3f3bc34fa2a67d46e48c1764f2bb2f7ae67}"

.venv/bin/python -c "from vllm.model_executor.models.registry import ModelRegistry as R
assert 'Qwen4MoeForConditionalGeneration' in R.get_supported_archs(), 'this vLLM build does not support Qwen4'"

# Prebuilt FlashInfer kernels; without them vLLM compiles them on the first start (needs nvcc and ninja).
.venv/bin/vllm download-kernels || echo "no prebuilt kernels, vLLM will compile them"

[ -d llama.cpp ] || git clone --depth 1 --branch "${LLAMA_TAG:-v1.1.1}" https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --target llama-server -j "$(nproc)"

.venv/bin/python - <<'PY'
import json
from huggingface_hub import snapshot_download
for name, m in json.load(open("config.json"))["models"].items():
    print("downloading", name, flush=True)
    snapshot_download(m["repo"], revision=m["revision"], allow_patterns=m["include"], local_dir=f"models/{name}")
PY

mkdir -p results
{ nvidia-smi; .venv/bin/vllm --version; llama.cpp/build/bin/llama-server --version; } 2>&1 | tee results/versions.txt
