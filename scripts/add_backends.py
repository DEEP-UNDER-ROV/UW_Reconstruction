import argparse
import subprocess
import sys
from pathlib import Path

import yaml

WORKSPACE = Path(__file__).resolve().parents[1]


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Add every backend in backends.yaml as a pinned git submodule")
    parser.add_argument("--backends_file", default="backends.yaml")
    parser.add_argument("--param_dir", default=str(WORKSPACE / "backends"))
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    backends = yaml.safe_load((Path(args.param_dir) / args.backends_file).read_text())["backends"]
    for name, backend in backends.items():
        target = Path("backends") / name / "upstream"
        if not backend["url"]:
            print(f"skip {name}: no url in {args.backends_file}")
            continue
        if (WORKSPACE / target).exists():
            print(f"skip {name}: {target} already exists")
            continue
        command = ["git", "-C", str(WORKSPACE), "submodule", "add"]
        if backend.get("branch"):
            command += ["-b", backend["branch"]]
        command += [backend["url"], str(target)]
        print(" ".join(command))
        if not args.dry_run:
            subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
