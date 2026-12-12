#!/bin/bash
# Multilingual pass: Nemotron on FLEURS while its server is still up, then the Cohere vLLM run,
# then Cohere (transformers) on FLEURS.
cd ~/mb-work/cohere-vs-nemotron-asr
until grep -q -E "NEMOTRON DONE" logs/run-nemotron.log; do sleep 20; done
PY=$PWD/venv-cohere/bin/python; A=repo/scripts/asr_compare; M=testset/public_manifest_fleurs.jsonl
for mode in hint auto; do
  $PY $A/run_asr.py nemotron --manifest $M --root testset --out results/nemotron-$mode.jsonl --lang-mode $mode
done
echo FLEURS NEMOTRON DONE
./run_cohere_vllm.sh > logs/run-cohere-vllm.log 2>&1
docker rm -f cohere-asr 2>/dev/null
export HF_HOME=$PWD/hf HF_HUB_OFFLINE=1
for mode in hint auto; do
  $PY $A/run_asr.py cohere-hf --manifest $M --root testset --out results/cohere-$mode.jsonl --lang-mode $mode
done
echo ALL DONE
