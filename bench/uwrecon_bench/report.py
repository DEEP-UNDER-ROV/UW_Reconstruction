import csv
import json
from pathlib import Path

COLUMNS = ["scene", "method", "experiment", "fair", "masked", "views", "psnr", "ssim",
           "lpips_vgg", "lpips_alex", "lpips_vgg_gs", "lpips_alex_gs",
           "primitives", "train_time_s", "peak_gpu_mem_gb", "fps", "run"]


def collect_summaries(runs_root):
    summaries = []
    for path in sorted(Path(runs_root).rglob("metrics/summary.json")):
        summaries.append(json.loads(path.read_text(encoding="utf-8")))
    return summaries


def sort_key(summary):
    return summary.get("scene", ""), summary.get("experiment", ""), -summary.get("psnr", 0.0)


def write_table(summaries, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for summary in sorted(summaries, key=sort_key):
            writer.writerow(summary)


def format_value(value):
    if isinstance(value, float):
        return f"{value:.4f}" if abs(value) < 1 else f"{value:.2f}"
    return "" if value is None else str(value)


def print_table(summaries, columns):
    rows = [[format_value(summary.get(column)) for column in columns] for summary in sorted(summaries, key=sort_key)]
    widths = [max([len(column)] + [len(row[i]) for row in rows]) for i, column in enumerate(columns)]
    print("  ".join(column.ljust(width) for column, width in zip(columns, widths)))
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)))
