#!/bin/bash
# Code, checkpoint (7 GB) and environment under ~/chenyb/validation/pi05-row04. Can be started again.
set -euo pipefail
source ~/chenyb/env.sh
W=~/chenyb/validation/pi05-row04; mkdir -p $W; cd $W
checkout() { [ -d $1 ] || git clone -q --filter=blob:none $2 $1; git -C $1 checkout -q $3 2>/dev/null || { git -C $1 fetch -q origin; git -C $1 checkout -q $3; }; }
checkout RL-Kernel https://github.com/abinzzz/RL-Kernel.git 32c87154d2e779ee44b376b1141ba5805cf1702a &
checkout rlinf https://github.com/RLinf/RLinf 926e01daf04e814e632f98371f7f79a9f84811e2 &
checkout vllm-omni https://github.com/vllm-project/vllm-omni 99214dfcfe1a280762f4753ac4cfaa8d80b43e79 &
wait
[ -d venv ] || uv venv -q --python 3.12 venv
uv pip install -q -p venv/bin/python --no-deps -r "$(dirname "$(readlink -f "$0")")/requirements.txt"
uv pip install -q -p venv/bin/python --no-deps ./vllm-omni
venv/bin/hf download RLinf/RLinf-Pi05-LIBERO-SFT --revision 45ccfcc4e28634f1576ebf78cab0fbe2fd82432d --local-dir ckpt
