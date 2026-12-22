"""Kaggle GPU runner for Gap 1.1 Milestone S17."""
from __future__ import annotations
import os, shutil, subprocess, sys, zipfile
from pathlib import Path
import torch

def main() -> None:
    print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available!")
    work_dir = Path("/kaggle/working/project")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    input_root = Path("/kaggle/input")
    zips = list(input_root.rglob("gap11_bundle.zip"))
    if zips:
        with zipfile.ZipFile(zips[0], "r") as zf:
            zf.extractall(work_dir)
    else:
        markers = list(input_root.rglob("run_s17_closure_neural_gpu.py"))
        shutil.copytree(markers[0].parents[1], work_dir, dirs_exist_ok=True)
    os.chdir(work_dir)
    sys.path.insert(0, str(work_dir))
    out_dir = "/kaggle/working/results/s17_closure_neural"
    subprocess.run([sys.executable, "-u", "experiments/run_s17_closure_neural_gpu.py", "--out-dir", out_dir], check=True)
    shutil.copy2(f"{out_dir}/summary_s17_closure_neural.json", "/kaggle/working/summary_s17_closure_neural.json")
    print("S17 completed cleanly!", flush=True)

if __name__ == "__main__":
    main()
