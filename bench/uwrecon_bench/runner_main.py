import argparse
import sys

from uwrecon_bench import runner


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run every method of an experiment on every scene, then score them")
    parser.add_argument("--experiment_file", required=True, help="file name inside param_dir, e.g. experiments/m0_baselines.yaml")
    parser.add_argument("--bench_file", default="bench/default.yaml")
    parser.add_argument("--param_dir", default="config")
    parser.add_argument("--set", action="append", default=[], metavar="a.b.c=value", help="applies to every run")
    parser.add_argument("--dry_run", action="store_true", help="print the planned runs and commands only")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    plans = runner.plan_runs(args.param_dir, args.experiment_file, args.set)
    if args.dry_run:
        for plan in plans:
            print(plan.label())
            print("  " + " ".join(str(part) for part in runner.adapter_command(plan.resolved, "<run_dir>")))
        return 0
    summaries = runner.execute(plans, args.bench_file, args.param_dir)
    return 0 if len(summaries) == len(plans) else 1


if __name__ == "__main__":
    raise SystemExit(main())
