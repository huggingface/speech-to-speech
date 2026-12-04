#!/bin/bash
# Run every measurement against the vLLM server on :8000 and store reports under WORK/results.
#
#   [STEPS="latency probe tools"] [EXTRA_BODY=JSON] run_suite.sh LABEL
#
# EXTRA_BODY is merged into the direct requests of the latency and probe steps, e.g.
# '{"chat_template_kwargs":{"enable_thinking":false}}' for models that reason by default. The
# tool-use step goes through the speech-to-speech server, which already disables thinking.
#
# Run from the repository root with its virtualenv in .venv. Starts its own fake speech services
# and speech-to-speech server for the tool-use eval and stops only those two when it ends.
set -uo pipefail

LABEL="$1"
WORK="${WORK:-$HOME/mb-work/qwen4-vs-gemma4}"
RESULTS="$WORK/results"
BASE="${BASE:-http://localhost:8000/v1}"
PY=.venv/bin/python
mkdir -p "$RESULTS" "$WORK/logs"
STEPS="${STEPS:-latency probe tools}"
extra=()
if [ -n "${EXTRA_BODY:-}" ]; then extra=(--extra-body "$EXTRA_BODY"); fi

if [[ " $STEPS " == *" latency "* ]]; then
echo "== latency $(date)"
$PY scripts/llm_compare/bench_latency.py --base-url "$BASE" --model llm --label "$LABEL" "${extra[@]}" \
  --out "$RESULTS/lat-short-$LABEL.json" --prompt-tokens 2000 --modes warm cold --concurrency 1 8 32 --turns 3
$PY scripts/llm_compare/bench_latency.py --base-url "$BASE" --model llm --label "$LABEL" "${extra[@]}" \
  --out "$RESULTS/lat-long-$LABEL.json" --prompt-tokens 40000 --modes warm cold --concurrency 1 4 --turns 2
fi

if [[ " $STEPS " == *" probe "* ]]; then
echo "== probe $(date)"
$PY scripts/llm_compare/probe_spoken.py --base-url "$BASE" --model llm --label "$LABEL" "${extra[@]}" \
  --out "$RESULTS/probe-$LABEL.json" --reps 3 --concurrency 8 > "$RESULTS/probe-$LABEL.summary.txt"
fi

if [[ " $STEPS " == *" tools "* ]]; then
echo "== tools $(date)"
$PY -m speech_to_speech.evals.tool_conversations fake-speech --port 8090 > "$WORK/logs/fake-$LABEL.log" 2>&1 &
fake_pid=$!
$PY -m speech_to_speech.evals.tool_conversations server-config --out "$WORK/cfg-$LABEL.json" \
  --backend chat-completions --model llm --base-url "$BASE" --pipelines 8
.venv/bin/speech-to-speech serve "$WORK/cfg-$LABEL.json" > "$WORK/logs/s2s-$LABEL.log" 2>&1 &
server_pid=$!
trap 'kill "$fake_pid" "$server_pid" 2>/dev/null' EXIT
# Each pipeline warms up in turn; wait for the Realtime port instead of guessing.
for _ in $(seq 1 120); do
  (exec 3<>/dev/tcp/127.0.0.1/8765) 2>/dev/null && break
  sleep 5
done
$PY -m speech_to_speech.evals.tool_conversations run --out "$RESULTS/tools-conv-$LABEL.json" \
  --label "$LABEL" --reps 20 --concurrency 6
$PY -m speech_to_speech.evals.tool_conversations run --out "$RESULTS/tools-first-$LABEL.json" \
  --label "$LABEL" --set first-turns --reps 10 --concurrency 6
fi
echo "SUITE DONE $(date)"
