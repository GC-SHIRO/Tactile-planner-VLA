#!/usr/bin/env bash
# One trial of doc/exp2_success_rate.md, on 118 from the repository root:
#   bash scripts/xtrainer/run_trial.sh touch 01                  # touch model, server port 8000
#   bash scripts/xtrainer/run_trial.sh no_touch 10 --record-video  # no-touch model, port 8001, with video
# Logs go to $EXP (default ~/Gelsight/experiments/exp2_success_rate), never into the repository.
# The client settings are the same for both models. An existing trial ID is refused.
set -euo pipefail
MODEL=${1:-}; ID=${2:-}; VIDEO=${3:-}
EXP=${EXP:-$HOME/Gelsight/experiments/exp2_success_rate}
HOST=${HOST:-192.168.20.20}
case $MODEL in
  touch) PORT=${PORT:-8000} ;;
  no_touch) PORT=${PORT:-8001} ;;
  *) echo "usage: $0 touch|no_touch NN [--record-video]" >&2; exit 2 ;;
esac
[[ $ID =~ ^[0-9]{2}$ ]] || { echo "trial ID must be two digits, e.g. 01" >&2; exit 2; }
[[ -z $VIDEO || $VIDEO == --record-video ]] || { echo "unknown option $VIDEO" >&2; exit 2; }

NAME=${MODEL}_${ID}
DIR=$EXP/logs/$MODEL
mkdir -p "$DIR" "$EXP/video"
if compgen -G "$DIR/${NAME}_*" > /dev/null || [[ -e $EXP/video/$NAME ]]; then
  echo "$NAME already has logs in $EXP; use the next ID" >&2; exit 1
fi
if [[ -n $VIDEO ]]; then
  LOG=(--record-video "$EXP/video/$NAME")  # control.jsonl is written inside the video folder
else
  LOG=(--log-control --control-log-path "$DIR/${NAME}_control.jsonl")
fi

cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD/src:$PWD:$PWD/third_party/lingbot-touch HF_HUB_OFFLINE=1
CONSOLE=$DIR/${NAME}_console.log
echo "$NAME start $(date -Is) host $HOST:$PORT commit $(git rev-parse --short HEAD)" | tee "$CONSOLE"
set +e  # keep going after a failed run to log its exit status
# tee -i: Ctrl+C reaches only the client, so its last log lines still reach the file.
${PYTHON:-python} scripts/xtrainer/run_real.py --host "$HOST" --port "$PORT" --task "Tighten the cup lid." --execute \
  --max-steps 1500 --stop-threshold 0.95 --stop-hold-s 0 \
  --rtc-request-every 2 --joint-ema-alpha 0.5 --gripper-ema-alpha 0.7 --max-joint-step 0.08 \
  "${LOG[@]}" 2>&1 | tee -ia "$CONSOLE"
status=${PIPESTATUS[0]}
echo "$NAME end $(date -Is) exit $status" | tee -a "$CONSOLE"
exit "$status"
