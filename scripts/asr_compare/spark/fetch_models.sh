#!/bin/bash
cd ~/mb-work/cohere-vs-nemotron-asr
source ./env.sh
for r in CohereLabs/cohere-transcribe-2.0 CohereLabs/cohere-transcribe-2.0-vllm nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4 CohereLabs/cohere-transcribe-2.0-nano; do
  for attempt in $(seq 1 60); do
    echo "=== $r attempt $attempt $(date)"
    if uvx --from huggingface_hub hf download "$r" > /dev/null 2>logs/fetch-err.log; then echo "OK $r"; break; fi
    tail -1 logs/fetch-err.log; sleep 15
  done
done
echo "ALL DONE $(date)"
