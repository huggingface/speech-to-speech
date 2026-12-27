#!/bin/bash
# Auto-language session test: Cohere arms on its vLLM image, then the Nemotron baseline.
cd ~/mb-work/cohere-vs-nemotron-asr && source env.sh
until grep -q -E "Status: (Downloaded|Image is up to date)" logs/pull-cohere-vllm.log && grep -q "OK CohereLabs/cohere-transcribe-2.0-vllm" logs/fetch.log && grep -q "^MERGED" logs/build-auto2.log; do sleep 20; done
RUN="uv run --no-project --python 3.12 --with httpx --with soundfile --with numpy --with jiwer --with lingua-language-detector python"
SIM="repo/scripts/asr_compare/auto_sessions.py --root testset --manifest testset/auto_manifest.jsonl testset/public_manifest.jsonl --cache results/auto-cache.jsonl"
COHERE_ARMS="cohere-auto cohere-en cohere-oracle cohere-lock-1 cohere-lock-2 cohere-track-1-2 cohere-track-2-2 cohere-track-2-3"
docker rm -f nemotron-asr cohere-asr 2>/dev/null
docker run -d --name cohere-asr --gpus all --ipc host -p 127.0.0.1:8001:8000 \
  -v $PWD/hf:/root/.cache/huggingface -e HF_HUB_OFFLINE=1 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_MAX_AUDIO_PREPROCESS_WORKERS=3 \
  vllm/vllm-openai:cohere-asr-v2 CohereLabs/cohere-transcribe-2.0-vllm --served-model-name cohere --trust-remote-code \
  --max-num-seqs 1024 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.2
for i in $(seq 1 120); do curl -sf -m 5 http://127.0.0.1:8001/health >/dev/null && break; sleep 10; done
curl -sf -m 5 http://127.0.0.1:8001/health >/dev/null || { echo "COHERE NOT READY"; docker logs --tail 40 cohere-asr; exit 1; }
echo COHERE READY $(date)
$RUN $SIM --arms $COHERE_ARMS --out results/auto-sessions-cohere.json
$RUN repo/scripts/asr_compare/wrong_hint.py cohere --root testset --manifest testset/auto_manifest.jsonl --cache results/auto-cache.jsonl --out results/wrong-hint-cohere.json
docker rm -f cohere-asr
echo COHERE ARMS DONE
until grep -q "OK nvidia/NVIDIA-Nemotron" logs/fetch.log; do sleep 20; done
SNAP=$(ls -d hf/hub/models--nvidia--NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4/snapshots/*/ | head -1)
SNAP=/root/.cache/huggingface/${SNAP#hf/}
docker run -d --name nemotron-asr --gpus all --ipc host -p 127.0.0.1:8000:8000 \
  -v $PWD/hf:/root/.cache/huggingface -v $PWD/flashinfer-cache:/flashinfer \
  -e HF_HUB_OFFLINE=1 -e VLLM_PLUGINS="" -e VLLM_USE_V2_MODEL_RUNNER=1 -e FLASHINFER_WORKSPACE_BASE=/flashinfer \
  vllm/vllm-openai:qwen4-arm64-cu132 "${SNAP%/}" \
  --served-model-name nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4 \
  --host 0.0.0.0 --port 8000 --dtype bfloat16 --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.35 --max-model-len 65536 \
  --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --enable-chunked-prefill --no-enable-prefix-caching --mm-processor-cache-gb 0 \
  --limit-mm-per-prompt '{"audio":{"count":1,"length":57600000}}' \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --speculative-config "{\"method\":\"mtp\",\"model\":\"${SNAP%/}\",\"num_speculative_tokens\":8}"
for i in $(seq 1 180); do curl -sf -m 5 http://127.0.0.1:8000/health >/dev/null && break; sleep 10; done
curl -sf -m 5 http://127.0.0.1:8000/health >/dev/null || { echo "NEMOTRON NOT READY"; docker logs --tail 40 nemotron-asr; exit 1; }
echo NEMOTRON READY $(date)
$RUN $SIM --arms nemotron-auto nemotron-oracle $COHERE_ARMS --out results/auto-sessions.json
$RUN repo/scripts/asr_compare/wrong_hint.py nemotron --root testset --manifest testset/auto_manifest.jsonl --cache results/auto-cache.jsonl --out results/wrong-hint-nemotron.json
docker rm -f nemotron-asr
echo AUTO SESSIONS DONE
