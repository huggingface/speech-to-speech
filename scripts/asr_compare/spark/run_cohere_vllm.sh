#!/bin/bash
# Serves Cohere Transcribe 2.0 on its vLLM image with the model card's flags, after Nemotron is done.
cd ~/mb-work/cohere-vs-nemotron-asr
until grep -q -E "NEMOTRON DONE|CONTAINER EXITED|NOT READY" logs/run-nemotron.log && grep -q -E "Status: (Downloaded|Image is up to date)" logs/pull-cohere-vllm.log; do sleep 20; done
docker rm -f nemotron-asr cohere-asr 2>/dev/null
docker run -d --name cohere-asr --gpus all --ipc host -p 127.0.0.1:8001:8000 \
  -v $PWD/hf:/root/.cache/huggingface -e HF_HUB_OFFLINE=1 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_MAX_AUDIO_PREPROCESS_WORKERS=3 \
  -e VLLM_MAX_AUDIO_DECODE_DURATION_S=4000 -e VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=700 \
  -e VLLM_MAX_AUDIO_DECODE_BYTES=536870912 \
  vllm/vllm-openai:cohere-asr-v2 CohereLabs/cohere-transcribe-2.0-vllm --served-model-name cohere --trust-remote-code \
  --max-num-seqs 1024 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.2 \
  --kernel-config '{"ir_op_priority":{"rms_norm":["vllm_c","native"],"fused_add_rms_norm":["vllm_c","native"]}}' \
  --compilation-config '{"custom_ops":["none","+rotary_embedding","+silu_and_mul"],"max_cudagraph_capture_size":1024,"decode_cudagraph_capture_request_sizes":[1,2,4,8,16,24,32,48,64,96,128,192,256,384,512,768,1024]}'
for i in $(seq 1 120); do
  curl -sf -m 5 http://127.0.0.1:8001/health >/dev/null && break
  docker ps -q -f name=cohere-asr | grep -q . || { echo "CONTAINER EXITED"; docker logs --tail 60 cohere-asr; exit 1; }
  sleep 10
done
curl -sf -m 5 http://127.0.0.1:8001/health >/dev/null || { echo "NOT READY"; docker logs --tail 60 cohere-asr; exit 1; }
echo READY $(date)
PY=$PWD/venv-cohere/bin/python; A=repo/scripts/asr_compare; U=http://127.0.0.1:8001/v1
for mode in hint auto; do
  $PY $A/run_asr.py cohere-vllm --url $U --manifest testset/say_manifest.jsonl testset/public_manifest.jsonl --root testset --out results/cohere-vllm-$mode.jsonl --lang-mode $mode
done
nvidia-smi --query-compute-apps=used_memory --format=csv,noheader > results/cohere-vllm-vram.txt
(cd $A && $PY latency_bench.py cohere-vllm --url $U --source ~/mb-work/cohere-vs-nemotron-asr/testset/long_speech.wav --out ~/mb-work/cohere-vs-nemotron-asr/results/latency-cohere-vllm.json)
docker logs cohere-asr > logs/cohere-vllm.log 2>&1
echo COHERE VLLM DONE
