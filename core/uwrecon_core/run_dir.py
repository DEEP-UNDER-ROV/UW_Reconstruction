import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path


def make_run_dir(runs_root, scene_name, method_name, experiment_name, stamp=None):
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    path = Path(runs_root) / scene_name / method_name / experiment_name / stamp
    path.mkdir(parents=True, exist_ok=False)
    return path


def git_revision(repo_path):
    try:
        commit = subprocess.run(["git", "-C", str(repo_path), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo_path), "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ("-dirty" if dirty else "")


def write_provenance(run_path, resolved_params, repos):
    run_path = Path(run_path)
    resolved_params.dump(run_path / "params_resolved.yaml")
    record = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(),
        "revisions": {name: git_revision(path) for name, path in repos.items()},
    }
    (run_path / "provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record
