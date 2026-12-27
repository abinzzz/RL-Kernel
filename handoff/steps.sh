#!/bin/bash
# steps.sh CARD FOLDER: all four steps on one card. A step that has its result is skipped, so it can be started again.
cd ~/chenyb/validation/pi05-row04
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=1 PYTHONPATH=$PWD/rlinf
export HF_HOME=$PWD/hf CAP=${CAP:-0.91}
D=$2; H=$(dirname "$(readlink -f "$0")"); py() { venv/bin/python "$H/full.py" "$@"; }
git -C RL-Kernel rev-parse HEAD > $D.commit
(while sleep 60; do nvidia-smi -i $1 --query-compute-apps=timestamp,pid,used_memory --format=csv,noheader; done) > $D.apps & W=$!
trap "kill $W" EXIT  # $D.apps shows who shared the card during the timing
[ -f $D/native_runs.json ] || { [ -d $D ] && mv $D $D.failed-$(date +%s); timeout 5h venv/bin/python "$H/full.py" native $D > $D-native.txt 2>&1 || exit 1; }
[ -f $D/5-inputs.safetensors ] || py record $D > $D-record.txt 2>&1 || exit 1
[ -f $D/limits.json ] || py run $D > $D-run.txt 2>&1 || exit 1
py time $D > $D-time.txt 2>&1
