#!/usr/bin/env bash

set -euo pipefail

MODE=gpu
MODEL=""
PORT=8000
MAX_MODEL_LEN=8192
TENSOR_PARALLEL_SIZE=1
GPU_MEMORY_UTILIZATION=0.85

usage() {
    echo "Использование: bash docker/run_vllm.sh [--mode gpu|cpu] [--model NAME] [--port PORT]"
    echo "  [--max-model-len N] [--tensor-parallel-size N] [--gpu-memory-utilization X]"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --mode) MODE="${2:-}"; shift 2 ;;
        --model) MODEL="${2:-}"; shift 2 ;;
        --port) PORT="${2:-}"; shift 2 ;;
        --max-model-len) MAX_MODEL_LEN="${2:-}"; shift 2 ;;
        --tensor-parallel-size) TENSOR_PARALLEL_SIZE="${2:-}"; shift 2 ;;
        --gpu-memory-utilization) GPU_MEMORY_UTILIZATION="${2:-}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 1 ;;
    esac
done

case "$MODE" in
    gpu|cpu) ;;
    *) echo "Режим: gpu или cpu" >&2; exit 1 ;;
esac

if [ -z "$MODEL" ]; then
    if [ "$MODE" = "cpu" ]; then MODEL="Qwen/Qwen3-4B"; else MODEL="Qwen/Qwen3-8B-FP8"; fi
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="$ROOT/src/config.py"
TMP="$(mktemp)"
sed "s|^MODEL = .*|MODEL = \"$MODEL\"|" "$CONFIG" > "$TMP"
cat "$TMP" > "$CONFIG"
rm -f "$TMP"

if [ "$MODE" = "cpu" ]; then
    IMAGE="vllm/vllm-openai-cpu:latest"
else
    IMAGE="vllm/vllm-openai:latest"
fi

docker info >/dev/null 2>&1 || { echo "Docker недоступен" >&2; exit 1; }

HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
mkdir -p "$HF_CACHE"

ARGS=(run --rm --name vllm -d --ipc=host -p "${PORT}:8000" -v "${HF_CACHE}:/root/.cache/huggingface")
if [ "$MODE" = "gpu" ]; then
    ARGS+=(--gpus all)
fi
ARGS+=("$IMAGE" --model "$MODEL" --enable-auto-tool-choice --tool-call-parser hermes --max-model-len "$MAX_MODEL_LEN")
if [ "$MODE" = "gpu" ]; then
    ARGS+=(--gpu-memory-utilization "$GPU_MEMORY_UTILIZATION")
    if [ "$TENSOR_PARALLEL_SIZE" -gt 1 ]; then
        ARGS+=(--tensor-parallel-size "$TENSOR_PARALLEL_SIZE")
    fi
fi

echo "Запуск vLLM ($MODE): $MODEL"
docker "${ARGS[@]}"

echo "Ожидание API..."
end=$((SECONDS + 1800))
while [ "$SECONDS" -lt "$end" ]; do
    if curl -sf "http://localhost:${PORT}/v1/models" >/dev/null 2>&1; then
        echo "Готово: http://localhost:${PORT}/v1"
        exit 0
    fi
    sleep 5
done

echo "vLLM не поднялся за 30 минут (docker logs vllm)" >&2
exit 1
