"""Kaggle GPU runner for Gap 1.1 Milestone S21 (v32)."""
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
    zips = list(Path("/kaggle/input").rglob("gap11_bundle.zip"))
    if zips:
        with zipfile.ZipFile(zips[0], "r") as zf:
            zf.extractall(work_dir)
    else:
        markers = list(Path("/kaggle/input").rglob("run_s21_alg1_closure_operator_gpu.py"))
        shutil.copytree(markers[0].parents[1], work_dir, dirs_exist_ok=True)
    os.chdir(work_dir)
    sys.path.insert(0, str(work_dir))
    out_dir = "/kaggle/working/results/s21_alg1_closure_operator"
    subprocess.run([sys.executable, "-u", "experiments/run_s21_alg1_closure_operator_gpu.py", "--out-dir", out_dir], check=True)
    shutil.copy2(f"{out_dir}/summary_s21_alg1_closure_operator.json", "/kaggle/working/summary_s21_alg1_closure_operator.json")
    print("S21 completed cleanly!", flush=True)

if __name__ == "__main__":
    main()
