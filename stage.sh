#!/bin/bash
# stage.sh — distrata two-host stage runner: ./stage.sh start [ids] [n] | stop | status | stats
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

srv_pid() { ssh -o ConnectTimeout=8 tr42 'pgrep -x strata-dsv41 | head -1' 2>/dev/null; }

stop() {
    pkill -9 -x strata-dsv41 2>/dev/null
    ssh -o ConnectTimeout=8 tr42 'pkill -9 -x strata-dsv41' 2>/dev/null
    sleep 1
    rm -f "$PID_CLI"
    local l=$(pgrep -x strata-dsv41) r=$(srv_pid)
    [ -z "$l$r" ] && echo "stopped (both hosts)" || echo "WARN: still running: tr4=[${l:-none}] tr42=[${r:-none}]"
}

start() {
    local ids="${1:-$IDS_DEFAULT}" n="${2:-$N_DEFAULT}"
    pkill -x strata-dsv41 2>/dev/null
    ssh -o ConnectTimeout=8 tr42 'pkill -x strata-dsv41' 2>/dev/null
    sleep 2
    echo "starting tr42 server (3080 Ti, layers 30-39, :5201) ..."
    ssh tr42 "nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 $EXE42 --pack $PACK --gpus 0 --layers 30-40 --stage server=5201 --max-context 16384 -v > $LOG_SRV 2>&1 < /dev/null & echo SRV_PID=\$!" | grep -o 'SRV_PID=[0-9]*' || echo "WARN: server pid not reported"
    local ok=0
    for i in $(seq 1 240); do
        ssh tr42 "grep -q listening $LOG_SRV" 2>/dev/null && { ok=1; break; }
        ssh tr42 "pgrep -x strata-dsv41 >/dev/null" 2>/dev/null || { echo "server died:"; ssh tr42 "tail -5 $LOG_SRV"; return 1; }
        sleep 2
    done
    [ $ok -eq 1 ] || { echo "server did not come up in 480 s"; return 1; }
    echo "server listening; starting tr4 client (2x3090, layers 0-29, ids=$ids n=$n) ..."
    nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 DS4_SPLIT=15,15 $EXE4 \
        --pack $PACK --gpus 0,1 --layers 0-30 --stage client=10.0.0.2:5201 \
        --max-context 16384 --ids "$ids" --n "$n" -v > "$LOG_CLI" 2>&1 < /dev/null &
    echo $! > "$PID_CLI"
    echo "client started (pid $(cat $PID_CLI)); log: $LOG_CLI — watch with: $0 stats"
}

status() {
    local cp=$(pgrep -x strata-dsv41 | head -1)
    local sp=$(srv_pid)
    echo "client (tr4 2x3090): $([ -n "$cp" ] && echo "running pid $cp" || echo not running)"
    echo "server (tr42 3080Ti): $([ -n "$sp" ] && echo "running pid $sp" || echo not running)"
    [ -f "$LOG_CLI" ] && { echo "--- client tail:"; tail -3 "$LOG_CLI"; }
    ssh -o ConnectTimeout=8 tr42 "[ -f $LOG_SRV ] && { echo '--- server tail:'; tail -3 $LOG_SRV; }" 2>/dev/null
    return 0
}

stats() {
    echo "=== client (tr4):"
    [ -f "$LOG_CLI" ] && grep -E "prompt: |decode: " "$LOG_CLI" | tail -4
    [ -f "$LOG_CLI" ] && echo "hops sent: $(grep -c 'hop sent' "$LOG_CLI")  answered: $(grep -c 'hop done' "$LOG_CLI")"
    echo "=== server (tr42):"
    ssh -o ConnectTimeout=8 tr42 "grep -E 'stage server: [0-9]+ tokens' $LOG_SRV | tail -2; echo windows done: \$(grep -c 'tail sent' $LOG_SRV)" 2>/dev/null
    echo "=== GPU:"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/tr4  /'
    ssh -o ConnectTimeout=8 tr42 "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/tr42 /'" 2>/dev/null
}

case "$1" in
    start)  start "$2" "$3" ;;
    stop)   stop ;;
    status) status ;;
    stats)  stats ;;
    *) echo "usage: $0 start [ids_csv] [n] | stop | status | stats" ; exit 1 ;;
esac
