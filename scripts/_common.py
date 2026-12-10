"""Shared helpers for scripts/: repo paths, .env loading, Kaggle CLI calls with secret redaction."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

BUILD = ROOT / "kaggle" / "build"
CODE_BUILD = BUILD / "code"
ARTIFACTS = ROOT / "artifacts"
RESULTS_RAW = ROOT / "results" / "raw"
PUSH_LOG = ROOT / "kaggle" / "push_log.jsonl"   # not in jobs/: jobs/ is bundled
BUNDLED = ["src", "jobs", "requirements-kaggle.txt"]


def load_env() -> dict:
    from dotenv import dotenv_values
    vals = {k: (v or "").strip() for k, v in dotenv_values(ROOT / ".env").items()}
    for k in ("KAGGLE_USERNAME", "CODE_DATASET_SLUG"):
        if not vals.get(k):
            vals[k] = os.environ.get(k, "")
    if not vals.get("KAGGLE_USERNAME"):
        sys.exit("KAGGLE_USERNAME missing in .env")
    vals.setdefault("CODE_DATASET_SLUG", "prunelab-code")
    vals["CODE_DATASET_SLUG"] = vals["CODE_DATASET_SLUG"] or "prunelab-code"
    return vals


ENV = load_env()
USER = ENV["KAGGLE_USERNAME"]
CODE_DATASET = f"{USER}/{ENV['CODE_DATASET_SLUG']}"
_SECRETS = [v for k, v in ENV.items() if v and ("TOKEN" in k or "KEY" in k)]


def redact(s: str) -> str:
    for v in _SECRETS:
        s = s.replace(v, "<redacted>")
    return s


def kaggle_exe() -> str:
    exe = Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle")
    return str(exe) if exe.exists() else (shutil.which("kaggle") or "kaggle")


def kaggle(*args: str, check: bool = True, quiet: bool = False) -> subprocess.CompletedProcess:
    """Run the Kaggle CLI with credentials from .env injected into the child environment only."""
    env = dict(os.environ)
    env.update({k: v for k, v in ENV.items() if v})
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run([kaggle_exe(), *args], env=env, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    r.stdout, r.stderr = redact(r.stdout or ""), redact(r.stderr or "")
    if not quiet:
        out = (r.stdout + ("\n" + r.stderr if r.stderr.strip() else "")).strip()
        if out:
            print(out)
    if check and r.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} failed (exit {r.returncode})")
    return r


def kernel_ref(slug: str) -> str:
    return f"{USER}/{slug}"


def load_manifest(job: str) -> dict:
    return json.loads((ROOT / "jobs" / f"{job}.json").read_text(encoding="utf-8"))


def now_local() -> str:
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d %H:%M")


def git_version(allow_dirty: bool = False) -> dict:
    def g(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    commit = g("rev-parse", "--short=12", "HEAD")
    dirty = bool(g("status", "--porcelain"))
    return {"commit": commit, "commit_full": g("rev-parse", "HEAD"), "dirty": dirty}


def bundle_matches(commit: str) -> bool:
    """True if the bundled paths are identical in `commit`, HEAD and the working tree."""
    r1 = subprocess.run(["git", "diff", "--quiet", commit, "HEAD", "--", *BUNDLED], cwd=ROOT)
    r2 = subprocess.run(["git", "status", "--porcelain", "--", *BUNDLED], cwd=ROOT, capture_output=True, text=True)
    return r1.returncode == 0 and not r2.stdout.strip()


def version_string(v: dict) -> str:
    return v["commit"] + ("-dirty" if v.get("dirty") else "")


def append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def quota() -> dict | None:
    """Parse `kaggle quota` (GPU used/remaining hours). Returns None if unavailable."""
    r = kaggle("quota", "--format", "json", check=False, quiet=True)
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError:
        r = kaggle("quota", check=False, quiet=True)
        for line in r.stdout.splitlines():
            parts = line.split()
            if parts and parts[0] == "GPU" and len(parts) >= 5:
                f = lambda s: float(s.rstrip("h"))
                return {"used_h": f(parts[1]), "remaining_h": f(parts[2]), "total_h": f(parts[3]),
                        "refresh": parts[4]}
        return None
    rows = data if isinstance(data, list) else data.get("rows", data.get("quotas", []))
    for row in rows if isinstance(rows, list) else []:
        if str(row.get("resource", "")).upper() == "GPU":
            f = lambda s: float(str(s).rstrip("h"))
            return {"used_h": f(row.get("used")), "remaining_h": f(row.get("remaining")),
                    "total_h": f(row.get("total")), "refresh": row.get("refreshAt") or row.get("refresh_at")}
    return None
