#!/bin/bash
# Waits for the environment and the test set, then runs Cohere (transformers) in both language modes.
cd ~/mb-work/cohere-vs-nemotron-asr && source env.sh
until grep -q "SETUP DONE" logs/setup-cohere.log && grep -q "^total" logs/build.log; do sleep 20; done
export HF_HUB_OFFLINE=1
PY=venv-cohere/bin/python; A=repo/scripts/asr_compare
$PY - <<'PY'
import json, numpy as np, soundfile as sf
rows=[json.loads(l) for l in open("testset/public_manifest.jsonl")]
clips=[sf.read("testset/"+r["path"],dtype="float32")[0] for r in rows if r["subset"]=="ami_long"][:25]
sf.write("testset/long_speech.wav", np.concatenate(clips), 16000, subtype="PCM_16")
print("long speech seconds", sum(map(len,clips))/16000)
PY
for mode in auto hint; do
  $PY $A/run_asr.py cohere-hf --manifest testset/say_manifest.jsonl testset/public_manifest.jsonl --root testset --out results/cohere-$mode.jsonl --lang-mode $mode
done
$PY $A/run_asr.py cohere-hf --manifest testset/say_manifest.jsonl testset/public_manifest.jsonl --root testset --out results/cohere-clean-hint.jsonl --lang-mode hint --transcript-mode clean --subsets ami_short ami_long one_word short_reply command names
(cd $A && ~/mb-work/cohere-vs-nemotron-asr/$PY latency_bench.py cohere-hf --source ~/mb-work/cohere-vs-nemotron-asr/testset/long_speech.wav --out ~/mb-work/cohere-vs-nemotron-asr/results/latency-cohere-hf.json)
nvidia-smi --query-compute-apps=used_memory --format=csv,noheader > results/cohere-hf-vram.txt
echo COHERE HF DONE
