import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from uwrecon_core import colmap_io, scene


def upstream_names(group, joiner="_"):
    # method.training.heartbeat.start_iter -> heartbeat_start_iter, the flat names the 3DGS-family scripts use
    flat = {}
    for name, value in group.flat().items():
        flat[name.replace(".", joiner)] = value
    return flat


def test_view_names(spec):
    model = colmap_io.read_model(spec.sparse_path)
    registered = [Path(image.name).name for image in model.images.values()]
    _, test = scene.split_names(registered, spec.test_every)
    return test


def latest_iteration_dir(test_dir):
    candidates = []
    for path in Path(test_dir).glob("ours_*"):
        match = re.fullmatch(r"ours_(\d+)", path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"no ours_<iteration> folder in {test_dir}")
    return max(candidates)[1]


def export_test_renders(index_named_dir, spec, output_dir):
    # 3DGS-family render.py names test renders 00000.png ... in sorted test-view order
    renders = sorted(Path(index_named_dir).glob("*.png"))
    names = test_view_names(spec)
    if len(renders) != len(names):
        raise RuntimeError(f"{len(renders)} renders in {index_named_dir} for {len(names)} test views")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for render, name in zip(renders, names):
        shutil.copy2(render, output_dir / (Path(name).stem + ".png"))
    return len(names)


def write_stats(run_path, stats):
    path = Path(run_path) / "run.json"
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    existing.update(stats)
    path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")


def run_logged(command, cwd, log_path, extra_env=None):
    env = dict(os.environ)
    # a sourced ROS install puts its python3.12 packages on PYTHONPATH, they break every conda env
    env.pop("PYTHONPATH", None)
    env.update({key: str(value) for key, value in (extra_env or {}).items()})
    start = time.time()
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("$ " + " ".join(str(part) for part in command) + "\n")
        log.flush()
        process = subprocess.Popen([str(part) for part in command], cwd=cwd, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        process.wait()
    if process.returncode != 0:
        raise RuntimeError(f"command failed with code {process.returncode}, see {log_path}")
    return time.time() - start

