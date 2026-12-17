#!/bin/bash
# stage.sh — distrata two-host stage runner: ./stage.sh start [ids] [n] | serve | stop | status | stats [SECONDS|live]
# stats with an interval (seconds, or "live" = 10) refreshes continuously until Ctrl-C.
#
# toplogy: tr4 client (2x RTX 3090, layers 0-29 + head, DS4_SPLIT 15,15)
#          tr42 server (RTX 3080 Ti, layers 30-39)  — TCP :5201 on the 10.0.0.0/24 testnet
# card mapping is mandatory (CUDA ordinals on tr4 are FASTEST_FIRST): PCI_BUS_ID pins CVD to nvidia-smi indices.
# the tr42 server accepts exactly ONE client connection per start: rerun `start` for each new run.

PACK=/dd2/lmstudio/Models/packs/deepseek-v4.1-flash-ist-das-2.00bpw
EXE4=/dd2/andrei/distrata/build-ds4/strata-dsv41
EXE42=/dd2/andrei/distrata/bin/strata-dsv41
LOG_CLI=/tmp/stage_cli_tr4.log
LOG_SRV=/tmp/stage_srv_tr42.log
PID_CLI=/tmp/stage_cli_tr4.pid
IDS_DEFAULT=1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16
N_DEFAULT=8
SERVE_CFG=/dd2/andrei/distrata/serve-split.json
SERVE_LOG=/tmp/stage_serve_tr4.log
SERVE_ELOG=/tmp/stage_serve_engine.log
SERVE_PID=/tmp/stage_serve_tr4.pid
SERVE_PORT=8080
PY=/dd2/venv-strata/bin/python
FRONT_PAT="serve.server.*serve-split.json"

srv_pid() { ssh -o ConnectTimeout=8 tr42 'pgrep -x strata-dsv41 | head -1' 2>/dev/null; }

kill_all() {
    pkill -9 -x strata-dsv41 2>/dev/null
    pkill -9 -f "$FRONT_PAT" 2>/dev/null
    ssh -o ConnectTimeout=8 tr42 'pkill -9 -x strata-dsv41' 2>/dev/null
}

stop() {
    kill_all
    sleep 3
    rm -f "$PID_CLI" "$SERVE_PID"
    local l=$(pgrep -x strata-dsv41) r=$(srv_pid) f=$(pgrep -f "$FRONT_PAT" | head -1)
    [ -z "$l$f$r" ] && echo "stopped (both hosts)" || echo "WARN: still running: tr4=[${l:-none} front=${f:-none}] tr42=[${r:-none}]"
}

start_srv() {
    echo "starting tr42 server (3080 Ti, layers 30-39, :5201) ..."
    ssh tr42 "nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 $EXE42 --pack $PACK --gpus 0 --layers 30-40 --stage server=5201 --max-context 266240 -v > $LOG_SRV 2>&1 < /dev/null & echo SRV_PID=\$!" | grep -o 'SRV_PID=[0-9]*' || echo "WARN: server pid not reported"
    local i
    for i in $(seq 1 240); do
        ssh -o ConnectTimeout=8 tr42 "grep -q listening $LOG_SRV" 2>/dev/null && return 0
        ssh -o ConnectTimeout=8 tr42 "pgrep -x strata-dsv41 >/dev/null" 2>/dev/null || { echo "server died:"; ssh tr42 "tail -5 $LOG_SRV"; return 1; }
        sleep 2
    done
    echo "server did not come up in ~480 s"; return 1
}

start() {
    local ids="${1:-$IDS_DEFAULT}" n="${2:-$N_DEFAULT}"
    kill_all
    sleep 2
    start_srv || return 1
    echo "server listening; starting tr4 client (2x3090, layers 0-29, ids=$ids n=$n) ..."
    nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 DS4_SPLIT=15,15 $EXE4 \
        --pack $PACK --gpus 0,1 --layers 0-30 --stage client=10.0.0.2:5201 \
        --max-context 266240 --ids "$ids" --n "$n" -v > "$LOG_CLI" 2>&1 < /dev/null &
    echo $! > "$PID_CLI"
    echo "client started (pid $(cat $PID_CLI)); log: $LOG_CLI — watch with: $0 stats"
}

serve() {
    kill_all
    sleep 2
    start_srv || return 1
    echo "server listening; starting HTTP front-end :$SERVE_PORT (engine load ~3-5 min; READY then listens)"
    ( cd /dd2/speedy && DS4_SPLIT=15,15 setsid nohup "$PY" -m serve.server --engine strata \
        --config "$SERVE_CFG" --port "$SERVE_PORT" > "$SERVE_LOG" 2>&1 < /dev/null & echo $! > "$SERVE_PID" )
    echo "front-end pid $(cat $SERVE_PID); try it once READY — $0 status / $0 stats"
    echo "API base: http://10.0.0.1:$SERVE_PORT/v1 (key: $(basename $SERVE_CFG), chmod 600)"
}

status() {
    local cp=$(pgrep -x strata-dsv41 | head -1)
    local sp=$(srv_pid)
    local fp=$(pgrep -f "$FRONT_PAT" | head -1)
    echo "client (tr4 2x3090): $([ -n "$cp" ] && echo "running pid $cp" || echo not running)"
    echo "front-end (tr4 :$SERVE_PORT): $([ -n "$fp" ] && echo "running pid $fp" || echo not running)"
    echo "  :$SERVE_PORT: $(ss -ltn 2>/dev/null | grep -q ":$SERVE_PORT " && echo listening || echo not listening)"
    echo "server (tr42 3080Ti): $([ -n "$sp" ] && echo "running pid $sp" || echo not running)"
    [ -f "$LOG_CLI" ] && { echo "--- client tail:"; tail -3 "$LOG_CLI"; }
    [ -f "$SERVE_LOG" ] && { echo "--- front-end tail:"; tail -3 "$SERVE_LOG"; }
    [ -f "$SERVE_ELOG" ] && { echo "--- engine tail:"; tail -3 "$SERVE_ELOG"; }
    ssh -o ConnectTimeout=8 tr42 "[ -f $LOG_SRV ] && { echo '--- server tail:'; tail -3 $LOG_SRV; }" 2>/dev/null
    return 0
}

_stats() {
    echo "=== client (tr4):"
    [ -f "$LOG_CLI" ] && grep -E "prompt: |decode: " "$LOG_CLI" | tail -4
    [ -f "$LOG_CLI" ] && echo "hops sent: $(grep -c 'hop sent' "$LOG_CLI")  answered: $(grep -c 'hop done' "$LOG_CLI")"
    echo "=== server (tr42):"
    ssh -o ConnectTimeout=8 tr42 "grep -E 'stage server: [0-9]+ tokens' $LOG_SRV | tail -2; echo windows done: \$(grep -c 'tail sent' $LOG_SRV)" 2>/dev/null
    echo "=== serve (front-end :$SERVE_PORT):"
    ss -ltn 2>/dev/null | grep ":$SERVE_PORT " | head -1 | sed 's/^/listener: /' || echo "not listening"
    [ -f "$SERVE_LOG" ] && tail -4 "$SERVE_LOG"
    local key=$(python3 -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["api_key"])' "$SERVE_CFG" 2>/dev/null)
    [ -n "$key" ] && { echo -n "health: "; curl -s -m 4 -H "Authorization: Bearer $key" "http://127.0.0.1:$SERVE_PORT/health"; echo; }
    echo "=== GPU:"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/tr4  /'
    ssh -o ConnectTimeout=8 tr42 "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/tr42 /'" 2>/dev/null
}

stats() {
    local iv="${1:-0}"
    [ "$iv" = live ] && iv=10
    case "$iv" in ''|*[!0-9]*) echo "stats: interval must be a number of seconds (or 'live' = 10); one-shot with no arg" >&2; return 1 ;; esac
    if [ "$iv" -eq 0 ]; then _stats; return; fi
    while :; do
        printf '\033[H\033[2J'
        printf '%s  (stats every %s s, Ctrl-C to quit)\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$iv"
        echo
        _stats
        sleep "$iv"
    done
}

case "$1" in
    start)  start "$2" "$3" ;;
    serve)  serve ;;
    stop)   stop ;;
    status) status ;;
    stats)  stats "$2" ;;
    *) echo "usage: $0 start [ids_csv] [n] | serve | stop | status | stats [SECONDS|live]" ; exit 1 ;;
esac
