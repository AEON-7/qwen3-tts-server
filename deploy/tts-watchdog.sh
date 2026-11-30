#!/usr/bin/env bash
# Restart the TTS unit when it has been up for 15 minutes or more but /health does not answer or reports
# a wedged generator (a request that made no progress for 45 s). Run it from a timer, see
# qwen3-tts-watchdog.timer.
#   TTS_UNIT              unit name (default qwen3-tts)
#   TTS_HEALTH_URL        default http://127.0.0.1:8002/health
#   TTS_WATCHDOG_DRY_RUN  1 = report instead of restarting
UNIT="${TTS_UNIT:-qwen3-tts}"
URL="${TTS_HEALTH_URL:-http://127.0.0.1:8002/health}"
[ "$(systemctl --user is-active "$UNIT")" = active ] || exit 0
since=$(systemctl --user show "$UNIT" -p ActiveEnterTimestampMonotonic --value)
now=$(awk '{printf "%d", $1*1000000}' /proc/uptime)
[ $(( (now - since) / 1000000 )) -lt 900 ] && exit 0
bad() { h=$(curl -s -m 10 "$URL"); [ -z "$h" ] || echo "$h" | grep -q '"wedged":true'; }
if bad; then
  sleep 20
  if bad; then
    echo "tts-watchdog: restarting $UNIT (health='${h:0:120}')"
    [ "${TTS_WATCHDOG_DRY_RUN:-0}" = 1 ] || systemctl --user restart "$UNIT"
  fi
fi
