"""Kaggle GPU runner for Gap 1.1 Milestone S7 (2D Burgers DWR + T=2.0 Burgers stress test)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import torch


def main() -> None:
    print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count(), flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available in this Kaggle kernel!")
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
        markers = list(input_root.rglob("run_s7_strengthening_gpu.py"))
        if not markers:
            raise RuntimeError(f"S7 files missing in /kaggle/input: {list(input_root.rglob('*'))}")
        src_root = markers[0].parents[1]
        print("Copying auto-extracted dataset from:", src_root, flush=True)
        shutil.copytree(src_root, work_dir, dirs_exist_ok=True)

    os.chdir(work_dir)
    sys.path.insert(0, str(work_dir))
    assert (work_dir / "src" / "diagnostics" / "dwr_burgers_2d.py").exists()
    assert (work_dir / "experiments" / "run_s7_strengthening_gpu.py").exists()

    # Fast unit check of new 2D DWR primitives on Kaggle runtime
    subprocess.run([sys.executable, "-m", "pytest", "tests/test_dwr_burgers_2d.py", "-v"], check=True)

    out_dir = "/kaggle/working/results/s7_strengthening"
    subprocess.run(
        [sys.executable, "-u", "experiments/run_s7_strengthening_gpu.py", "--out-dir", out_dir],
        check=True,
    )
    shutil.copy2(
        f"{out_dir}/summary_s7_strengthening.json",
        "/kaggle/working/summary_s7_strengthening.json",
    )
    print("S7 GPU suite completed cleanly!", flush=True)


if __name__ == "__main__":
    main()
