#!/bin/bash
# Loop-1 authoring sweep with the thermal governor.  Usage:
#   scripts/loop1_sweep.sh <log-tag> "<author args>" ["<author args>" ...]
# Each argument string is one variant; e.g.
#   scripts/loop1_sweep.sh s5 "--model qwen3.5:9b --mode skeleton --no-numpy --toolkit full --hint recipe --attempts 8 --repairs 2 --seed 20260957"
# Models are unloaded and the machine rests (ALGOFINDER_THERMAL_BETWEEN_RUNS, default 300 s)
# between variants; every model call inside the author rests through the governor too.
set -u
cd "$(dirname "$0")/.."
tagbase=$1; shift
unload() { for m in qwen3.5:9b qwen2.5-coder:7b qwen2.5-coder:1.5b; do curl -s --max-time 10 http://localhost:11434/api/generate -d "{\"model\": \"$m\", \"keep_alive\": 0}" >/dev/null; done; }
i=0
for args in "$@"; do
  i=$((i+1)); tag="${tagbase}_$i"
  echo "=== $tag $(date -u +%H:%M:%S) $args"
  python3 -m algofinder.agents.thermal status | python3 -c "import json,sys; print('temps before:', json.load(sys.stdin)['temps'])"
  timeout 90m python3 -m algofinder.agents.library_author --log-dir public/results/loop1 --tag "$tag" $args 2>&1 | tail -25
  echo "=== $tag end $(date -u +%H:%M:%S)"
  unload
  python3 -m algofinder.agents.thermal wait --label "$tag"
done
echo "=== SWEEP $tagbase DONE $(date -u +%H:%M:%S)"
