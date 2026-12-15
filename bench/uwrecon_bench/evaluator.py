import csv
import json
from pathlib import Path

from uwrecon_core import colmap_io, scene
from uwrecon_bench import image_metrics


class EvaluationSetup:
    def __init__(self, params, run_path, renders_path=None):
        self.params = params
        self.run_path = Path(run_path)
        self.renders_path = Path(renders_path) if renders_path else self.run_path / "renders" / "test"
        self.spec = scene.SceneSpec.from_params(params, params.require("machine.data_root"))
        self.naming = params.get("bench.naming", "name")
        self.expected_width = params.get("scene.resolution.width")
        self.expected_height = params.get("scene.resolution.height")


def test_view_names(spec):
    model = colmap_io.read_model(spec.sparse_path)
    registered = [Path(image.name).name for image in model.images.values()]
    _, test = scene.split_names(registered, spec.test_every)
    return test


def list_renders(renders_path):
    return sorted(path for path in Path(renders_path).iterdir() if path.suffix.lower() in scene.IMAGE_SUFFIXES)


def pair_views(test_names, render_paths, naming):
    # returns (pairs, problems), each pair is (test image name, render path)
    problems = []
    if naming == "index":
        # 3DGS-style render.py writes 00000.png, 00001.png ... in sorted test-camera order
        if len(render_paths) != len(test_names):
            problems.append(f"{len(render_paths)} renders for {len(test_names)} test views")
        return list(zip(test_names, render_paths)), problems

    if naming != "name":
        raise ValueError(f"bench.naming must be name or index, got {naming!r}")
    render_by_stem = {path.stem: path for path in render_paths}
    pairs = []
    for name in test_names:
        stem = Path(name).stem
        if stem in render_by_stem:
            pairs.append((name, render_by_stem.pop(stem)))
        else:
            problems.append(f"no render for test view {name}")
    for stem in sorted(render_by_stem):
        problems.append(f"render {stem} is not a test view of this split")
    return pairs, problems


def read_run_record(run_path):
    record_path = Path(run_path) / "run.json"
    if not record_path.exists():
        return {}
    return json.loads(record_path.read_text(encoding="utf-8"))


def budget_problems(record, spec):
    primitives = record.get("primitives")
    if primitives is not None and primitives > spec.max_primitives:
        return [f"{primitives} primitives, budget is {spec.max_primitives}"]
    return []


def size_problem(name, rendered, reference, expected_width, expected_height):
    height, width = rendered.shape[:2]
    if rendered.shape != reference.shape:
        return f"{name}: render is {width}x{height}, ground truth is {reference.shape[1]}x{reference.shape[0]}"
    if expected_width and expected_height and (width, height) != (expected_width, expected_height):
        return f"{name}: render is {width}x{height}, scene.resolution is {expected_width}x{expected_height}"
    return None


def find_mask(spec, name):
    if spec.masks_path is None:
        return None
    for candidate in (spec.masks_path / name, spec.masks_path / (Path(name).stem + ".png")):
        if candidate.exists():
            return candidate
    return None


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def evaluate(setup, lpips=None, allow_unfair=False):
    test_names = test_view_names(setup.spec)
    pairs, problems = pair_views(test_names, list_renders(setup.renders_path), setup.naming)
    record = read_run_record(setup.run_path)
    problems += budget_problems(record, setup.spec)

    rows = []
    for name, render_path in pairs:
        rendered = image_metrics.load_rgb(render_path)
        reference = image_metrics.load_rgb(setup.spec.images_path / name)
        problem = size_problem(name, rendered, reference, setup.expected_width, setup.expected_height)
        if problem:
            problems.append(problem)
            continue

        mask = None
        if setup.spec.masks_path is not None:
            mask_path = find_mask(setup.spec, name)
            if mask_path is None:
                problems.append(f"{name}: scene.masks is set but there is no mask for this view")
                continue
            mask = image_metrics.load_mask(mask_path)
            if mask.shape != rendered.shape[:2]:
                problems.append(f"{name}: mask is {mask.shape[1]}x{mask.shape[0]}, render is {rendered.shape[1]}x{rendered.shape[0]}")
                continue

        row = {
            "view": name,
            "psnr": image_metrics.psnr(rendered, reference, mask),
            "ssim": image_metrics.ssim(rendered, reference, mask),
        }
        if lpips is not None:
            # lpips has no mask input, pixels outside the mask are set to black in both images
            row.update(lpips(image_metrics.apply_mask(rendered, mask), image_metrics.apply_mask(reference, mask)))
        rows.append(row)

    if problems and not allow_unfair:
        return None, problems

    summary = {
        "scene": setup.spec.name,
        "method": setup.params.get("method.name", "unknown"),
        "experiment": setup.params.get("experiment.name", "none"),
        "run": str(setup.run_path),
        "views": len(rows),
        "masked": setup.spec.masks_path is not None,
        "fair": not problems,
        "problems": problems,
    }
    metric_names = [key for key in (rows[0] if rows else {}) if key != "view"]
    for metric in metric_names:
        summary[metric] = mean([row[metric] for row in rows])
    for key in ("primitives", "train_time_s", "peak_gpu_mem_gb", "fps"):
        if key in record:
            summary[key] = record[key]
    write_outputs(setup.run_path / "metrics", rows, summary)
    return summary, problems


def write_outputs(metrics_path, rows, summary):
    metrics_path.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(metrics_path / "per_view.csv", "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (metrics_path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
