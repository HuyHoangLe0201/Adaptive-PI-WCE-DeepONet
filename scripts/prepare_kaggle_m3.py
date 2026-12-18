"""Stage updated Kaggle dataset & GPU kernel bundle for Milestone 3."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "kaggle" / "dataset_pkg"
KERNEL_DIR = ROOT / "kaggle" / "kernel_m3"


def _add_dir_to_zip(zf: zipfile.ZipFile, folder_path: Path, rel_root: Path) -> None:
    for p in folder_path.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            zf.write(p, p.relative_to(rel_root).as_posix())


def main() -> None:
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    bundle_zip = DATASET_DIR / "gap11_bundle.zip"
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for folder in ("src", "configs", "tests"):
            _add_dir_to_zip(zf, ROOT / folder, ROOT)
        zf.write(ROOT / "experiments" / "__init__.py", "experiments/__init__.py")
        for exp_file in (
            "run_milestone2_burgers_gpu.py",
            "run_milestone3_adaptive_ouu_gpu.py",
        ):
            zf.write(ROOT / "experiments" / exp_file, f"experiments/{exp_file}")
        zf.write(ROOT / "pyproject.toml", "pyproject.toml")

    ds_meta = {
        "title": "Gap 1.1 Adaptive PI-WCE Source",
        "id": "hoangle0201/gap-1-1-adaptive-wce",
        "licenses": [{"name": "MIT"}],
    }
    (DATASET_DIR / "dataset-metadata.json").write_text(
        json.dumps(ds_meta, indent=2), encoding="utf-8"
    )

    KERNEL_DIR.mkdir(parents=True, exist_ok=True)
    k_meta = {
        "id": "hoangle0201/gap-1-1-milestone-3-adaptive-ouu-gpu",
        "title": "Gap 1.1 Milestone 3 Adaptive OUU GPU",
        "code_file": "kaggle_run_m3.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": ["hoangle0201/gap-1-1-adaptive-wce"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (KERNEL_DIR / "kernel-metadata.json").write_text(
        json.dumps(k_meta, indent=2), encoding="utf-8"
    )

    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "id": "m3-header",
                "metadata": {},
                "source": [
                    "# Gap 1.1 (Paper B) — Milestone 3: Adaptive (Kt, P) Allen-Cahn, Risk-Averse OUU & Burgers Mode-0 Fix\n"
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "m3-setup",
                "metadata": {},
                "outputs": [],
                "source": [
                    "!nvidia-smi\n",
                    "import os, shutil, subprocess, zipfile\n",
                    "from pathlib import Path\n",
                    "import torch\n",
                    "\n",
                    "print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())\n",
                    "if not torch.cuda.is_available():\n",
                    "    raise RuntimeError('Enable GPU accelerator in Kaggle Notebook Settings!')\n",
                    "\n",
                    "work_dir = Path('/kaggle/working/project')\n",
                    "if work_dir.exists():\n",
                    "    shutil.rmtree(work_dir)\n",
                    "work_dir.mkdir(parents=True, exist_ok=True)\n",
                    "\n",
                    "input_root = Path('/kaggle/input')\n",
                    "zips = list(input_root.rglob('gap11_bundle.zip'))\n",
                    "if zips:\n",
                    "    print('Extracting bundle:', zips[0])\n",
                    "    with zipfile.ZipFile(zips[0], 'r') as zf:\n",
                    "        zf.extractall(work_dir)\n",
                    "else:\n",
                    "    proj_markers = list(input_root.rglob('run_milestone3_adaptive_ouu_gpu.py'))\n",
                    "    assert proj_markers, f'Milestone 3 files missing in /kaggle/input: {list(input_root.rglob(\"*\"))}'\n",
                    "    src_root = proj_markers[0].parents[1]\n",
                    "    print('Copying auto-extracted dataset from:', src_root)\n",
                    "    shutil.copytree(src_root, work_dir, dirs_exist_ok=True)\n",
                    "\n",
                    "os.chdir(work_dir)\n",
                    "assert (work_dir / 'experiments' / 'run_milestone3_adaptive_ouu_gpu.py').exists()\n",
                    "subprocess.run(['python', '-m', 'pytest', 'tests/'], check=True)\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "m3-run",
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, subprocess\n",
                    "from pathlib import Path\n",
                    "\n",
                    "subprocess.run([\n",
                    "    'python', '-u', '-m', 'experiments.run_milestone3_adaptive_ouu_gpu',\n",
                    "    '--device', 'cuda',\n",
                    "    '--output-dir', 'results/kaggle_m3',\n",
                    "], check=True)\n",
                    "\n",
                    "sp = Path('results/kaggle_m3/summary_milestone3_adaptive_ouu.json')\n",
                    "if sp.exists():\n",
                    "    print('\\n=== Milestone 3 Summary ===')\n",
                    "    print(json.dumps(json.loads(sp.read_text(encoding='utf-8')), indent=2))\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "m3-zip",
                "metadata": {},
                "outputs": [],
                "source": [
                    "import zipfile\n",
                    "from pathlib import Path\n",
                    "\n",
                    "zip_path = Path('/kaggle/working/milestone3_results.zip')\n",
                    "with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:\n",
                    "    for p in Path('results/kaggle_m3').rglob('*'):\n",
                    "        if p.is_file():\n",
                    "            zf.write(p, p.as_posix())\n",
                    "print('Created', zip_path, f'({zip_path.stat().st_size / 1e6:.2f} MB)')\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (KERNEL_DIR / "kaggle_run_m3.ipynb").write_text(
        json.dumps(nb, indent=1), encoding="utf-8"
    )
    print(f"Staged {bundle_zip} and {KERNEL_DIR}")


if __name__ == "__main__":
    main()
