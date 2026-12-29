#!/usr/bin/env bash
# Serve Mistral 5 Nano on spark.cu + EAGLE-3 on one DGX Spark. The GPU must be free (stop vLLM first: ./scripts/stop.sh).
# Env: MODEL_DIR  HOST=0.0.0.0 PORT=8000 NAME=nemochonk-nano  KV=6291456 (KV pool, tokens: 6 full 1M chats, the most that held in our fill test)  MAXBATCH=8  PROFILE=v12-crown|v12-lossless
#      CHUNK=16384 (prefill chunk)  GUARD_MIN=10 (GiB: the server is killed if free memory drops under this)  EXTRA="more engine flags"
# There is no login on the port. Keep it on a network you trust.
set -uo pipefail
R=${SPARKCU_HOME:-$HOME/sparkcu}; BIN=$R/src/build/spark-cu; HERE=$(cd "$(dirname "$0")" && pwd)
MODEL_DIR=${MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview}; HOST=${HOST:-0.0.0.0}; PORT=${PORT:-8000}
[ -x "$BIN" ] || { echo "no engine at $BIN, run install.sh"; exit 1; }
[ -f "$MODEL_DIR/params.json" ] || { echo "no model at $MODEL_DIR"; exit 1; }
[ "$(readlink "/proc/$(cat "$R/server.pid" 2>/dev/null)/exe" 2>/dev/null)" = "$BIN" ] && { echo "already running, use stop.sh first"; exit 1; }
a=$(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$a" -ge 85 ] || { echo "only $a GiB available, need 85+. Is another model running?"; exit 1; }
LOG=$R/logs/server_$(date -u +%Y%m%d_%H%M%S).log; ln -sfn "$LOG" "$R/logs/server_latest.log"
# The binary is started directly. --w1-bitplane-inplace keeps one copy of the expert weights and saves about 21 GiB.
SPARK_PREFILL_CHUNK=${CHUNK:-16384} setsid nohup choom -n 900 -- "$BIN" --model "$MODEL_DIR" --serve --host "$HOST" --port "$PORT" \
  --served-model-name "${NAME:-nemochonk-nano}" --max-batch "${MAXBATCH:-8}" --max-seq 1048576 --kv-tokens "${KV:-6291456}" \
  --preset "${PROFILE:-v12-crown}" --mtp 4 --batch-mtp 8 --eagle3-mtp "$R/models/eagle3_v10_crown.safetensors" \
  --w1-bitplane-inplace --no-global-sam ${EXTRA:-} > "$LOG" 2>&1 < /dev/null &
P=$!; echo $P > "$R/server.pid"; sleep 1
setsid nohup "$HERE/memguard.sh" "$P" "${GUARD_MIN:-10}" > /dev/null 2>&1 < /dev/null &
for i in $(seq 1 600); do
  curl -sf -m 2 "http://127.0.0.1:$PORT/v1/models" > /dev/null && { echo "ready on :$PORT after $i s"; exit 0; }
  [ -d /proc/$P ] || { echo "it died, end of $LOG:"; tail -20 "$LOG"; exit 1; }; sleep 1
done; echo "not ready after 10 min, see $LOG"; exit 1
