#!/bin/bash
# Serves Nemotron with the production flags (images/nemotron-transcribe/serve.sh in s2s-endpoint),
# except the memory fraction (the Spark has 120 GB unified memory) and the timing middleware,
# then runs the same clips and the latency benchmark.
cd ~/mb-work/cohere-vs-nemotron-asr
until grep -q "OK nvidia/NVIDIA-Nemotron" logs/fetch.log && grep -q "COHERE HF DONE" logs/run-cohere-hf.log; do sleep 20; done
SNAP=$(ls -d hf/hub/models--nvidia--NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4/snapshots/*/ | head -1)
SNAP=/root/.cache/huggingface/${SNAP#hf/}
docker rm -f nemotron-asr 2>/dev/null
docker run -d --name nemotron-asr --gpus all --ipc host -p 127.0.0.1:8000:8000 \
  -v $PWD/hf:/root/.cache/huggingface -v $PWD/flashinfer-cache:/flashinfer \
  -e HF_HUB_OFFLINE=1 -e VLLM_PLUGINS="" -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_MAX_AUDIO_DECODE_DURATION_S=3600 -e VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=180 \
  -e FLASHINFER_WORKSPACE_BASE=/flashinfer \
  vllm/vllm-openai:qwen4-arm64-cu132 "${SNAP%/}" \
  --enable-request-id-headers \
  --served-model-name nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4 \
  --host 0.0.0.0 --port 8000 --dtype bfloat16 --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.35 --max-model-len 65536 \
  --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --enable-chunked-prefill --no-enable-prefix-caching --mm-processor-cache-gb 0 \
  --limit-mm-per-prompt '{"audio":{"count":1,"length":57600000}}' \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --speculative-config "{\"method\":\"mtp\",\"model\":\"${SNAP%/}\",\"num_speculative_tokens\":8}"
for i in $(seq 1 180); do
  curl -sf -m 5 http://127.0.0.1:8000/health >/dev/null && break
  docker ps -q -f name=nemotron-asr | grep -q . || { echo "CONTAINER EXITED"; docker logs --tail 60 nemotron-asr; exit 1; }
  sleep 10
done
curl -sf -m 5 http://127.0.0.1:8000/health >/dev/null || { echo "NOT READY"; docker logs --tail 60 nemotron-asr; exit 1; }
echo READY $(date)
unset HTTPS_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy
PY=$PWD/venv-cohere/bin/python; A=repo/scripts/asr_compare
for mode in hint auto; do
  $PY $A/run_asr.py nemotron --manifest testset/say_manifest.jsonl testset/public_manifest.jsonl --root testset --out results/nemotron-$mode.jsonl --lang-mode $mode
done
nvidia-smi --query-compute-apps=used_memory --format=csv,noheader > results/nemotron-vram.txt
(cd $A && $PY latency_bench.py nemotron --source ~/mb-work/cohere-vs-nemotron-asr/testset/long_speech.wav --out ~/mb-work/cohere-vs-nemotron-asr/results/latency-nemotron.json)
docker logs nemotron-asr > logs/nemotron-vllm.log 2>&1
echo NEMOTRON DONE
