#!/bin/bash
# Start one model under vLLM in Docker with the flags the hosted deployment uses.
#
#   serve_vllm.sh gemma|qwen-fp8|qwen-nvfp4 [mtp|nomtp] [extra vllm args...]
#
# WORK holds the Hugging Face cache (WORK/hf) and logs (WORK/logs). The server listens on :8000.
set -euo pipefail

WORK="${WORK:-$HOME/mb-work/qwen4-vs-gemma4}"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen4-arm64-cu132}"
NAME="${NAME:-qg-vllm}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
GPU_FRACTION="${GPU_FRACTION:-0.80}"
model="$1"
mtp="${2:-mtp}"

common=(
  --host 0.0.0.0 --port 8000
  --trust-remote-code
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs 256
  --gpu-memory-utilization "$GPU_FRACTION"
  --enable-prefix-caching
  --async-scheduling
  --enable-chunked-prefill
  --max-num-batched-tokens 8192
  --enable-auto-tool-choice
  --generation-config vllm
)

case "$model" in
  gemma)
    args=(nvidia/Gemma-4-31B-IT-NVFP4 --served-model-name llm --quantization modelopt
      --limit-mm-per-prompt '{"image":4,"audio":0,"video":0}' --mm-processor-kwargs '{"max_soft_tokens":280}'
      --tool-call-parser gemma4 --reasoning-parser gemma4)
    spec='{"method":"mtp","model":"google/gemma-4-31B-it-assistant","num_speculative_tokens":1}'
    ;;
  qwen-fp8)
    args=(Qwen/Qwen4-35B-A3B-FP8 --served-model-name llm
      --limit-mm-per-prompt '{"image":4,"video":0}'
      --tool-call-parser "${QWEN_TOOL_PARSER:-qwen4}" --reasoning-parser "${QWEN_REASONING_PARSER:-qwen4}")
    spec='{"method":"mtp","num_speculative_tokens":1}'
    ;;
  qwen-nvfp4)
    args=(RadixArk/Qwen4-35B-A3B-NVFP4 --served-model-name llm --quantization modelopt
      --limit-mm-per-prompt '{"image":4,"video":0}'
      --tool-call-parser "${QWEN_TOOL_PARSER:-qwen4}" --reasoning-parser "${QWEN_REASONING_PARSER:-qwen4}")
    spec='{"method":"mtp","num_speculative_tokens":1}'
    ;;
  *) echo "unknown model $model" >&2; exit 2 ;;
esac
if [ "$mtp" = mtp ]; then
  args+=(--speculative-config "$spec")
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --gpus all --ipc host --dns 1.1.1.1 -p 8000:8000 \
  -e HF_HOME=/hf -e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" -v "$WORK/hf:/hf" \
  "$IMAGE" "${args[@]}" "${common[@]}" "${@:3}"
echo "started $NAME: $model $mtp; follow with: docker logs -f $NAME"
