"""full.py native|record|run|time FOLDER: the committed tools at 90a5dd78 with their own sizes, under a memory cap."""
import os
import sys
from pathlib import Path

import torch

work = Path.home() / "chenyb/validation/pi05-row04"
command, folder = sys.argv[1:]
sys.path.insert(0, str(work / "RL-Kernel"))
torch.cuda.set_per_process_memory_fraction(float(os.environ["CAP"]))
inputs = [str(work / "ckpt"), str(work / "rlinf"), folder]
if command == "native":
    import tools.validation.models.pi05_native_runs as tool

    sys.argv = ["x", *inputs]
else:
    import tools.validation.models.pi05_layer_calibration as tool

    sys.argv = ["x", command, *inputs]
tool.main()
