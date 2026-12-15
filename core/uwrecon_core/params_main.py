import argparse
import sys

from uwrecon_core import params


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Resolve layered parameter files and print the result")
    parser.add_argument("--config_file", nargs="+", required=True,
                        help="file names inside param_dir, later files override earlier ones")
    parser.add_argument("--param_dir", default="config")
    parser.add_argument("--set", action="append", default=[], metavar="a.b.c=value")
    parser.add_argument("--flat", action="store_true", help="print one dot-delimited name per line")
    parser.add_argument("--output", help="write the resolved yaml here instead of printing it")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    resolved = params.load(args.config_file, args.param_dir, args.set)
    if args.output:
        resolved.dump(args.output)
    elif args.flat:
        for name, value in resolved.flat().items():
            print(f"{name}: {value}")
    else:
        print(resolved.to_yaml(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
