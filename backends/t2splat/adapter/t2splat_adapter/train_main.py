import sys

from uwrecon_core import adapter_args
from t2splat_adapter import adapter


def main(argv=None):
    resolved, run_path = adapter_args.parse(sys.argv[1:] if argv is None else argv, "Train, render and export T2-Splat for one run")
    adapter.run(resolved, run_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
