import argparse
import sys

from uwrecon_core import params, scene


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Check that a scene follows the dataset contract")
    parser.add_argument("--config_file", nargs="+", required=True, help="machine file and dataset file")
    parser.add_argument("--param_dir", default="config")
    parser.add_argument("--set", action="append", default=[], metavar="a.b.c=value")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    resolved = params.load(args.config_file, args.param_dir, args.set)
    spec = scene.SceneSpec.from_params(resolved, resolved.require("machine.data_root"))
    problems = scene.check_layout(spec)
    if problems:
        print(f"{spec.name}: {len(problems)} problem(s)")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    train, test = scene.split_names(scene.list_images(spec.images_path), spec.test_every)
    print(f"{spec.name}: ok, {len(train)} train / {len(test)} test views")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
