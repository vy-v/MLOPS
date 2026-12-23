"""MLflow set-up: server with local fallback, plus the tags linking a run to code and data."""
import hashlib
import os
import subprocess
import urllib.request
from pathlib import Path

import yaml


def server_is_up(uri, timeout):
    try:
        with urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=timeout) as resp:
            return resp.status == 200
    except (OSError, ValueError):
        return False


def resolve_uri(cfg):
    uri = os.environ.get("MLFLOW_TRACKING_URI") or cfg["uri"]
    if uri.startswith("http") and not server_is_up(uri, cfg["timeout"]):
        print(f"[tracking] {uri} unreachable, falling back to {cfg['fallback_uri']}")
        return cfg["fallback_uri"]
    return uri


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def data_md5(raw_path):
    """Hash of the file actually used, and whether it matches the committed .dvc pointer."""
    actual = hashlib.md5(Path(raw_path).read_bytes()).hexdigest()
    pointer = Path(f"{raw_path}.dvc")
    tracked = yaml.safe_load(pointer.read_text())["outs"][0]["md5"] if pointer.exists() else None
    return actual, tracked == actual


def run_tags(raw_path):
    md5, matches = data_md5(raw_path)
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": str(status not in ("", "unknown")),
        "data_md5": md5,
        "data_matches_dvc_file": str(matches),
    }
