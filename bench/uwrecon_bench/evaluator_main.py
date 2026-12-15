import argparse
import sys

from uwrecon_core import params
from uwrecon_bench import evaluator, image_metrics


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Score one run's test renders against the scene's own test views")
    parser.add_argument("--config_file", nargs="+", required=True, help="machine, dataset and bench files")
    parser.add_argument("--param_dir", default="config")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--renders_dir", help="default: <run_dir>/renders/test")
    parser.add_argument("--set", action="append", default=[], metavar="a.b.c=value")
    parser.add_argument("--allow_unfair", action="store_true", help="write the summary even if checks fail")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    resolved = params.load(args.config_file, args.param_dir, args.set)
    setup = evaluator.EvaluationSetup(resolved, args.run_dir, args.renders_dir)

    lpips = None
    if resolved.get("bench.lpips.enable", True):
        lpips = image_metrics.Lpips(
            nets=resolved.get("bench.lpips.nets", ["vgg", "alex"]),
            conventions=resolved.get("bench.lpips.conventions", ["official", "gs"]),
            device=resolved.get("bench.device", "cuda"),
        )

    summary, problems = evaluator.evaluate(setup, lpips, args.allow_unfair)
    for problem in problems:
        print(f"  - {problem}", file=sys.stderr)
    if summary is None:
        print(f"not scored: {len(problems)} fairness problem(s), fix them or pass --allow_unfair", file=sys.stderr)
        return 1
    for key, value in summary.items():
        if key != "problems":
            print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
