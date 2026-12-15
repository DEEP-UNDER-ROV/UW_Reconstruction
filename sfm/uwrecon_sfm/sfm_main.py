import argparse
import sys

from uwrecon_core import params
from uwrecon_sfm import sfm


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run the rig SfM pipeline from parameter files")
    parser.add_argument("--config_file", nargs="+", required=True, help="machine file and sfm file")
    parser.add_argument("--param_dir", default="config")
    parser.add_argument("--set", action="append", default=[], metavar="a.b.c=value")
    parser.add_argument("--dry_run", action="store_true", help="print the environment and command only")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    resolved = params.load(args.config_file, args.param_dir, args.set)
    unknown = sfm.unknown_params(resolved)
    if unknown:
        print("unknown sfm parameters: " + ", ".join(unknown), file=sys.stderr)
        return 2
    return sfm.run(resolved, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
