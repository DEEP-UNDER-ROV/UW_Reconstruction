from uwrecon_core import params, scene
from t2splat_adapter import adapter


def resolved_params():
    return params.Params({
        "machine": {"data_root": "/data", "gpu": 1},
        "scene": {"name": "d5_dermaga", "path": "d5_dermaga_splat_half_cc", "budget": {"max_primitives": 1000000}},
        "method": {
            "upstream": {"dataset_preset": "mipnerf360", "scene_kind": "outdoor"},
            "training": {"iterations": 30000, "heartbeat": {"start_iter": 12000}},
            "texture": {"enable": True, "face_tex_res": 8, "iterations": 5000},
        },
    })


def test_upstream_config_maps_names():
    resolved = resolved_params()
    spec = scene.SceneSpec.from_params(resolved, "/data")
    config = adapter.upstream_config(resolved, spec, "/runs/x/backend")
    assert config["data"] == {"root": "/data", "output": "/runs/x/backend", "layout": "{scene}"}
    assert config["training"] == {"iterations": 30000, "heartbeat_start_iter": 12000}
    assert config["texture"] == {"face_tex_res": 8, "stage2_iterations": 5000}
    assert config["pipeline"] == {"texture": True}
    assert config["scenes"] == {"d5_dermaga_splat_half_cc": {"kind": "outdoor", "images": "images", "max_points": 1000000}}


def test_pipeline_command_clears_ros_pythonpath():
    resolved = resolved_params()
    spec = scene.SceneSpec.from_params(resolved, "/data")
    command = adapter.pipeline_command(resolved, spec, "/runs/x/upstream_config.yaml")
    assert command[:2] == ["bash", "-c"]
    assert command[2].startswith("unset PYTHONPATH && source scripts/env.sh && python scripts/run_pipeline.py")
    assert "--scenes d5_dermaga_splat_half_cc" in command[2]
    assert "--gpu 1" in command[2]
