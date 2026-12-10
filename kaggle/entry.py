"""Kaggle kernel entry point (template). scripts/push_job.py fills in JOB_ID and EXPECTED_CODE_VERSION.

Steps: log environment, find + verify the code bundle, extract it to /tmp/code, pip install
pinned extras, run prunelab.runner. The kernel always exits 0 so /kaggle/working is saved.
"""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

JOB_ID = "__JOB_ID__"
EXPECTED_CODE_VERSION = "__EXPECTED_CODE_VERSION__"
BUNDLE_NAME = "prunelab_code.tar.gz"
# Env overrides exist only for local end-to-end tests of this script.
CODE_DIR = os.environ.get("PRUNELAB_CODE_DIR", "/tmp/code")
WORK = os.environ.get("PRUNELAB_WORK", "/kaggle/working")
INPUT = os.environ.get("PRUNELAB_INPUT", "/kaggle/input")
START = time.time()


def sh(cmd):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
        return (r.stdout + r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f"<{cmd!r} failed: {e!r}>"


def log_env():
    info = {"job_id": JOB_ID, "expected_code_version": EXPECTED_CODE_VERSION,
            "start_unix": START, "python": sys.version.split()[0], "cpu_count": os.cpu_count()}
    try:
        import torch
        info.update({"torch": torch.__version__, "cuda": torch.version.cuda,
                     "cuda_available": torch.cuda.is_available(), "gpu_count": torch.cuda.device_count(),
                     "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                     "quant_engines": list(torch.backends.quantized.supported_engines)})
        import torchvision
        info["torchvision"] = torchvision.__version__
    except Exception as e:  # noqa: BLE001
        info["torch_error"] = repr(e)
    for p in (WORK, "/tmp"):
        try:
            du = shutil.disk_usage(p)
            info[f"disk_free_gb{p.replace('/', '_')}"] = round(du.free / 1e9, 1)
        except OSError:
            pass
    info["nvidia_smi"] = sh("nvidia-smi")
    info["lscpu_model"] = sh("lscpu | grep 'Model name'")
    info["mem"] = sh("free -g | head -2")
    print("==== prunelab environment ====")
    for k, v in info.items():
        print(f"{k}: {v}")
    print("==============================", flush=True)
    with open(os.path.join(WORK, "job_env.json"), "w") as f:
        json.dump(info, f, indent=2)
    return info


def find_bundle():
    """Return ('tar', path) or ('dir', path). Kaggle may or may not unpack archives in datasets."""
    found_dir = None
    for dirpath, dirnames, filenames in os.walk(INPUT):
        if BUNDLE_NAME in filenames:
            return "tar", os.path.join(dirpath, BUNDLE_NAME)
        if "VERSION" in filenames and os.path.isdir(os.path.join(dirpath, "src", "prunelab")):
            found_dir = dirpath
    if found_dir:
        return "dir", found_dir
    raise FileNotFoundError(f"code bundle not found under {INPUT}")


def install_code():
    kind, path = find_bundle()
    print(f"code bundle: {kind} {path}", flush=True)
    shutil.rmtree(CODE_DIR, ignore_errors=True)
    if kind == "tar":
        os.makedirs(CODE_DIR)
        with tarfile.open(path, "r:gz") as t:
            t.extractall(CODE_DIR, filter="data")
    else:
        shutil.copytree(path, CODE_DIR)
    with open(os.path.join(CODE_DIR, "VERSION")) as f:
        v = json.load(f)
    version = v["commit"] + ("-dirty" if v.get("dirty") else "")
    print(f"code VERSION: {version} (expected {EXPECTED_CODE_VERSION}) built {v.get('timestamp')}", flush=True)
    if version != EXPECTED_CODE_VERSION:
        raise RuntimeError(f"STALE CODE DATASET: bundle {version} != expected {EXPECTED_CODE_VERSION}")
    req = os.path.join(CODE_DIR, "requirements-kaggle.txt")
    # --no-deps: never let pip touch the image's torch/torchvision
    print(sh(f"{sys.executable} -m pip install --no-deps -q -r {req}")[-2000:], flush=True)
    sys.path.insert(0, os.path.join(CODE_DIR, "src"))
    os.environ["PRUNELAB_CODE_VERSION"] = version
    os.environ["PYTHONPATH"] = os.path.join(CODE_DIR, "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
    return version


def main():
    os.makedirs(WORK, exist_ok=True)
    try:
        log_env()
        install_code()
        from prunelab.runner import main as run_job
        run_job(["--job", JOB_ID, "--job-start", str(START), "--out", WORK, "--inputs", INPUT])
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()
        print(tb, flush=True)
        with open(os.path.join(WORK, "ENTRY_ERROR.txt"), "w") as f:
            f.write(tb)
    print(f"entry finished after {(time.time() - START) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
    sys.exit(0)
