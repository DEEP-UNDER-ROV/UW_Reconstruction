from uwrecon_core import params
from uwrecon_sfm import sfm


def test_yaml_becomes_rig_pipeline_env():
    p = params.Params({
        "machine": {"data_root": "/data", "calib_root": "/calib"},
        "sfm": {
            "raw": "d4", "work": "d4_tri_pinax",
            "rig": {"mode": "tri", "medium": "pinax", "pinax_dir": "pinax_d455"},
            "enhance": {"clahe": 3},
            "refine": {"distortion": True},
            "dense": {"fusion": {"block": 150}},
        },
    })
    command, env = sfm.build_command(p)
    assert command[-1] == "/data/d4"
    assert env["MODE"] == "tri"
    assert env["MEDIUM"] == "pinax"
    assert env["PINAX_DIR"] == "/calib/pinax_d455"
    assert env["WORK"] == "/data/d4_tri_pinax"
    assert env["CLAHE"] == "3"
    assert env["REFINE_DISTORTION"] == "1"
    assert env["FUSION_BLOCK"] == "150"
    assert "WATER" not in env


def test_typo_is_caught():
    p = params.Params({"sfm": {"raw": "d4", "dense": {"fusion": {"blok": 150}}}})
    assert sfm.unknown_params(p) == ["sfm.dense.fusion.blok"]


def test_rig_config_is_found_next_to_rig_pipeline():
    p = params.Params({"machine": {"data_root": "/data"},
                       "sfm": {"raw": "d4", "rig": {"config": "configs/d455_stereo_air_rig_config.json"}}})
    _, env = sfm.build_command(p)
    assert env["RIG_CONFIG"].endswith("sfm/colmap_rig/configs/d455_stereo_air_rig_config.json")
