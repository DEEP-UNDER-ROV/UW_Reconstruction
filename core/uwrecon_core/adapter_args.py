import argparse
from pathlib import Path

from uwrecon_core import params


def parse(argv, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config_file", default="params_resolved.yaml")
    parser.add_argument("--param_dir", required=True, help="the run directory")
    args = parser.parse_args(argv)
    resolved = params.load([args.config_file], args.param_dir)
    return resolved, Path(args.param_dir)


def upstream_dir(resolved, backend_name):
    configured = resolved.get(f"machine.backends.{backend_name}")
    if configured:
        return Path(configured).expanduser()
    return Path(resolved.require("machine.workspace")) / "backends" / backend_name / "upstream"
