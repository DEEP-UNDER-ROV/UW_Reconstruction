import os
import subprocess
from pathlib import Path

ENV_BY_PARAM = {
    "sfm.rig.mode": "MODE",
    "sfm.rig.medium": "MEDIUM",
    "sfm.rig.config": "RIG_CONFIG",
    "sfm.stages.from": "FROM",
    "sfm.stages.to": "TO",
    "sfm.slice": "SLICE",
    "sfm.layout.copy_images": "COPY",
    "sfm.layout.images": "IMAGES",
    "sfm.enhance.clahe": "CLAHE",
    "sfm.water.mode": "WATER",
    "sfm.mesh.method": "MESH",
    "sfm.mesh.poisson_trim": "POISSON_TRIM",
    "sfm.dense.slice": "DENSE_SLICE",
    "sfm.dense.cache_gb": "DENSE_CACHE_GB",
    "sfm.dense.fusion.min_pixels": "FUSION_MIN_PIXELS",
    "sfm.dense.fusion.thin": "FUSION_THIN",
    "sfm.dense.fusion.block": "FUSION_BLOCK",
    "sfm.matching.matcher": "MATCHER",
    "sfm.matching.overlap": "OVERLAP",
    "sfm.matching.vocab": "VOCAB",
    "sfm.matching.vocab_tree": "VOCAB_TREE",
    "sfm.matching.image_list": "IMAGE_LIST",
    "sfm.matching.use_gpu": "USE_GPU",
    "sfm.refine.intrinsics": "REFINE_INTRINSICS",
    "sfm.refine.focal": "REFINE_FOCAL",
    "sfm.refine.distortion": "REFINE_DISTORTION",
    "sfm.mapper.only": "MAPPER_ONLY",
    "sfm.mapper.rig_verification": "RIG_VERIFICATION",
    "sfm.mapper.ba_global_ratio": "BA_GLOBAL_RATIO",
    "sfm.mapper.ba_global_refinements": "BA_GLOBAL_REFINEMENTS",
    "sfm.mapper.ba_global_iterations": "BA_GLOBAL_ITERATIONS",
    "sfm.mapper.max_models": "MAX_MODELS",
    "sfm.mapper.snapshot_freq": "SNAPSHOT_FREQ",
    "sfm.mapper.max_runtime": "MAX_RUNTIME",
    "sfm.mapper.extra_args": "MAPPER_ARGS",
}
CALIB_PATH_PARAMS = {"sfm.matching.image_list", "sfm.matching.vocab_tree"}
DATA_PATH_PARAMS = {"sfm.layout.images"}

COLMAP_RIG = Path(__file__).resolve().parents[1] / "colmap_rig"
RIG_PIPELINE = COLMAP_RIG / "rig_pipeline.sh"


def env_value(value):
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def unknown_params(params):
    return sorted(name for name in params.flat() if name.startswith("sfm.") and name not in ENV_BY_PARAM
                  and name not in ("sfm.raw", "sfm.work", "sfm.rig.pinax_dir"))


def build_command(params):
    data_root = Path(params.require("machine.data_root"))
    calib_root = Path(params.get("machine.calib_root", data_root))
    raw = data_root / params.require("sfm.raw")

    env = {}
    for name, variable in ENV_BY_PARAM.items():
        if not params.has(name):
            continue
        value = params.get(name)
        if name in CALIB_PATH_PARAMS:
            value = calib_root / value
        elif name in DATA_PATH_PARAMS:
            value = data_root / value
        elif name == "sfm.rig.config":
            value = COLMAP_RIG / value
        env[variable] = env_value(value)
    if params.has("sfm.work"):
        env["WORK"] = str(data_root / params.get("sfm.work"))
    if params.has("sfm.rig.pinax_dir"):
        env["PINAX_DIR"] = str(calib_root / params.get("sfm.rig.pinax_dir"))
    return ["bash", str(RIG_PIPELINE), str(raw)], env


def run(params, dry_run=False):
    command, env = build_command(params)
    for variable, value in env.items():
        print(f"{variable}={value}")
    print(" ".join(command))
    if dry_run:
        return 0
    return subprocess.run(command, env={**os.environ, **env}).returncode
