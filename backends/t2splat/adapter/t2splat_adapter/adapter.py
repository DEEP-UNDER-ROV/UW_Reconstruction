import json
from pathlib import Path

import yaml

from uwrecon_core import adapter_args, backend, scene

TEXTURE_RENAMES = {"iterations": "stage2_iterations"}


def upstream_config(resolved, spec, output_root):
    method = resolved.sub("method")
    texture = backend.upstream_names(method.sub("texture"))
    texture_enabled = texture.pop("enable", True)
    texture = {TEXTURE_RENAMES.get(name, name): value for name, value in texture.items()}
    pipeline = backend.upstream_names(method.sub("pipeline"))
    pipeline["texture"] = texture_enabled
    return {
        "data": {"root": str(spec.root.parent), "output": str(output_root), "layout": "{scene}"},
        "pipeline": pipeline,
        "training": backend.upstream_names(method.sub("training")),
        "texture": texture,
        "scenes": {
            spec.root.name: {
                "kind": method.get("upstream.scene_kind", "outdoor"),
                "images": spec.images_dir,
                "max_points": spec.max_primitives,
            }
        },
    }


def pipeline_command(resolved, spec, config_path):
    python_call = " ".join([
        "python", "scripts/run_pipeline.py",
        "--dataset", resolved.get("method.upstream.dataset_preset", "mipnerf360"),
        "--config", str(config_path),
        "--scenes", spec.root.name,
        "--gpu", str(resolved.get("machine.gpu", 0)),
    ])
    # ROS leaks its PYTHONPATH into every shell, env.sh then prepends the T2-Splat extensions
    return ["bash", "-c", f"unset PYTHONPATH && source scripts/env.sh && {python_call}"]


def face_count(backend_scene_dir):
    counts_path = Path(backend_scene_dir) / "triangle_counts.json"
    if not counts_path.exists():
        return None
    return json.loads(counts_path.read_text(encoding="utf-8")).get("mesh_faces")


def run(resolved, run_path):
    spec = scene.SceneSpec.from_params(resolved, resolved.require("machine.data_root"))
    upstream = adapter_args.upstream_dir(resolved, "t2splat")
    output_root = run_path / "backend"

    config_path = run_path / "upstream_config.yaml"
    config_path.write_text(yaml.safe_dump(upstream_config(resolved, spec, output_root), sort_keys=False), encoding="utf-8")

    seconds = backend.run_logged(pipeline_command(resolved, spec, config_path), upstream,
                                 run_path / "backend.log", resolved.get("method.upstream.env_vars", {}))

    scene_output = output_root / spec.root.name
    renders = backend.latest_iteration_dir(scene_output / "test") / "renders"
    backend.export_test_renders(renders, spec, run_path / "renders" / "test")
    backend.write_stats(run_path, {"train_time_s": round(seconds, 1), "primitives": face_count(scene_output)})
