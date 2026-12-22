"""Kaggle GPU runner for Gap 1.1 Milestone S14 (De-confounded Cubic-Flux Ablation & DWR)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import torch


def main() -> None:
    print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available!")
    print("Device:", torch.cuda.get_device_name(0), flush=True)

    work_dir = Path("/kaggle/working/project")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    input_root = Path("/kaggle/input")
    zips = list(input_root.rglob("gap11_bundle.zip"))
    if zips:
        print("Extracting bundle:", zips[0], flush=True)
        with zipfile.ZipFile(zips[0], "r") as zf:
            zf.extractall(work_dir)
    else:
        markers = list(input_root.rglob("run_s14_cubic_deconfound_gpu.py"))
        if not markers:
            raise RuntimeError(f"S14 files missing in /kaggle/input: {list(input_root.rglob('*'))}")
        shutil.copytree(markers[0].parents[1], work_dir, dirs_exist_ok=True)

    os.chdir(work_dir)
    sys.path.insert(0, str(work_dir))
    subprocess.run([sys.executable, "-m", "pytest", "tests/test_v31_primitives.py", "tests/test_cubic_flux_primitives.py", "-v"], check=True)

    out_dir = "/kaggle/working/results/s14_cubic_deconfound"
    subprocess.run(
        [sys.executable, "-u", "experiments/run_s14_cubic_deconfound_gpu.py", "--out-dir", out_dir],
        check=True,
    )
    shutil.copy2(f"{out_dir}/summary_s14_cubic_deconfound.json", "/kaggle/working/summary_s14_cubic_deconfound.json")
    print("S14 GPU suite completed cleanly!", flush=True)


if __name__ == "__main__":
    main()
