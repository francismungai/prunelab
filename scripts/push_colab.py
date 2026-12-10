"""Prepare a Colab run: copy the code bundle to Google Drive and generate the notebook (Colab workflow).

    python scripts/push_colab.py --jobs J00,J02,J03            # writes to H:\\My Drive (Drive for desktop)

Writes:
  <Drive>/My Drive/prunelab/code/prunelab_code.tar.gz         (+ a copy named with the version)
  <Drive>/My Drive/Colab Notebooks/prunelab_colab.ipynb      (open it in Colab, L4 GPU, Run all)
  kaggle/build/colab/prunelab_colab.ipynb                    (local copy)
Outputs appear in <Drive>/My Drive/prunelab_runs/<slug>/ ; scripts/pull_colab.py copies them to artifacts/.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from _common import BUILD, CODE_BUILD, PUSH_LOG, append_jsonl, git_version, load_manifest, now_local, version_string
from build_code_bundle import build

DRIVE_COLAB_ROOT = "/content/drive/MyDrive"
CODE_SUBDIR = "prunelab/code"
RUNS_SUBDIR = "prunelab_runs"


def local_my_drive() -> Path:
    env = os.environ.get("PRUNELAB_MY_DRIVE")
    if env:
        return Path(env)
    for letter in "HGDEFIJKLMNOPQRSTUVWXYZ":
        p = Path(f"{letter}:/My Drive")
        if p.is_dir():
            return p
    raise SystemExit("Google Drive for desktop 'My Drive' not found (set PRUNELAB_MY_DRIVE)")


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def make_notebook(jobs: list[str], version: str, expect_gpu: str, budget_h: float) -> dict:
    jobs_s = ",".join(jobs)
    cells = [
        md(f"""
# prunelab: Colab runner

**Jobs:** `{jobs_s}` · **code version:** `{version}` · **GPU:** {expect_gpu}

**VS Code (Colab extension):** *Select Kernel → Colab → New Colab Server →* **GPU → {expect_gpu}**, then **Run All**.
**Browser:** *Runtime → Change runtime type →* **{expect_gpu} GPU**, then *Runtime → Run all*.

- All real runs must use the same GPU type; the run cell refuses any other GPU.
- Approve the Google Drive access prompt when the mount cell asks.
- Keep VS Code / the tab open. If the runtime disconnects, just **Run All again**: every run resumes from
  its last checkpoint in `My Drive/{RUNS_SUBDIR}/`.

Do not edit the cells; `scripts/push_colab.py` regenerates this notebook for every new job list.
"""),
        code("!nvidia-smi"),
        code("from google.colab import drive\ndrive.mount('/content/drive')"),
        code(f'''
import json, os, shutil, subprocess, sys, tarfile, time
EXPECTED_CODE_VERSION = {json.dumps(version)}
# Version-named file: a new file name cannot be served stale from Colab's Drive cache (an overwritten one can).
BUNDLE = "{DRIVE_COLAB_ROOT}/{CODE_SUBDIR}/prunelab_code_{version}.tar.gz"
for i in range(45):  # Drive for desktop may still be uploading it: wait up to 15 min
    if os.path.exists(BUNDLE):
        break
    if i == 0:
        print("waiting for", BUNDLE, "to sync to Google Drive ...", flush=True)
    time.sleep(20)
assert os.path.exists(BUNDLE), f"{{BUNDLE}} not on Drive after 15 min: check that Google Drive for desktop is syncing"
CODE = "/content/code"
shutil.rmtree(CODE, ignore_errors=True); os.makedirs(CODE)
with tarfile.open(BUNDLE, "r:gz") as t:
    t.extractall(CODE, filter="data")
v = json.load(open(f"{{CODE}}/VERSION"))
ver = v["commit"] + ("-dirty" if v.get("dirty") else "")
print("code VERSION", ver, "built", v.get("timestamp"))
assert ver == EXPECTED_CODE_VERSION, f"STALE CODE BUNDLE on Drive: {{ver}} != {{EXPECTED_CODE_VERSION}} (wait for Drive sync, then re-run)"
print(subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "-q", "-r", f"{{CODE}}/requirements-kaggle.txt"],
                     capture_output=True, text=True).stdout[-1000:])
import torch, torchvision
print("torch", torch.__version__, "torchvision", torchvision.__version__, "cuda", torch.version.cuda,
      "gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
'''),
        code(f'''
!cd /content/code && PRUNELAB_PLATFORM=colab PYTHONPATH=/content/code/src python -m prunelab.colab \\
    --jobs {jobs_s} --runs-root "{DRIVE_COLAB_ROOT}/{RUNS_SUBDIR}" --data-dir /content/data \\
    --budget-h {budget_h} --expect-gpu {expect_gpu}
'''),
        code("from google.colab import drive\ndrive.flush_and_unmount()\nprint('Drive flushed; outputs are in My Drive/prunelab_runs/')"),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": expect_gpu, "provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", required=True, help="comma-separated, run in order (e.g. J00,J02,J03)")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--budget-h", type=float, default=22.0)
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()
    jobs = [j.strip() for j in a.jobs.split(",") if j.strip()]
    for j in jobs:
        load_manifest(j)  # must exist (and be committed: it ships in the bundle)
    v = build(a.allow_dirty)
    ver = version_string(v)
    drive = local_my_drive()
    code_dir = drive / CODE_SUBDIR
    code_dir.mkdir(parents=True, exist_ok=True)
    src = CODE_BUILD / "prunelab_code.tar.gz"
    shutil.copy2(src, code_dir / "prunelab_code.tar.gz")
    shutil.copy2(src, code_dir / f"prunelab_code_{ver}.tar.gz")
    nb = make_notebook(jobs, ver, a.gpu, a.budget_h)
    out_local = BUILD / "colab" / "prunelab_colab.ipynb"
    out_local.parent.mkdir(parents=True, exist_ok=True)
    out_local.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    nb_dir = drive / "Colab Notebooks"
    nb_dir.mkdir(exist_ok=True)
    shutil.copy2(out_local, nb_dir / "prunelab_colab.ipynb")
    (drive / "prunelab_runs").mkdir(exist_ok=True)
    append_jsonl(PUSH_LOG, {"when": now_local(), "what": "colab", "jobs": jobs, "code_version": ver,
                            "gpu": a.gpu, "budget_h": a.budget_h})
    print(f"code bundle {ver} -> {code_dir}")
    print(f"notebook -> {nb_dir / 'prunelab_colab.ipynb'} (jobs {jobs}, GPU {a.gpu})")


if __name__ == "__main__":
    main()
