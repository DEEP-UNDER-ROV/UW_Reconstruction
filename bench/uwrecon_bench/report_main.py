import argparse
import sys

from uwrecon_core import params
from uwrecon_bench import report

SHORT_COLUMNS = ["scene", "method", "experiment", "fair", "views", "psnr", "ssim", "lpips_vgg", "primitives"]


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Collect every scored run into one results table")
    parser.add_argument("--config_file", nargs="+", required=True, help="machine file")
    parser.add_argument("--param_dir", default="config")
    parser.add_argument("--output", help="default: <runs_root>/results.csv")
    parser.add_argument("--include_unfair", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    resolved = params.load(args.config_file, args.param_dir)
    runs_root = resolved.require("machine.runs_root")
    summaries = report.collect_summaries(runs_root)
    if not args.include_unfair:
        summaries = [summary for summary in summaries if summary.get("fair")]
    output = args.output or f"{runs_root}/results.csv"
    report.write_table(summaries, output)
    report.print_table(summaries, SHORT_COLUMNS)
    print(f"\n{len(summaries)} run(s) written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
