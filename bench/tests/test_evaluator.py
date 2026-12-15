import json

import numpy as np
from PIL import Image

from uwrecon_core import colmap_io, params
from uwrecon_bench import evaluator, report

NAMES = [f"{i:03d}.png" for i in range(9)]


def save(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def make_scene(root, size=(16, 12)):
    width, height = size
    rng = np.random.default_rng(0)
    for name in NAMES:
        save(root / "images" / name, rng.integers(0, 256, (height, width, 3), dtype=np.uint8))
    camera = colmap_io.Camera(1, "PINHOLE", width, height, np.array([20.0, 20.0, width / 2, height / 2]))
    images = {i + 1: colmap_io.Image(i + 1, np.array([1.0, 0, 0, 0]), np.zeros(3), 1, name) for i, name in enumerate(NAMES)}
    colmap_io.write_model(colmap_io.Model({1: camera}, images, {}), root / "sparse" / "0")


def setup_for(tmp_path, extra=None):
    tree = {
        "machine": {"data_root": str(tmp_path / "data")},
        "scene": {"name": "toy", "path": "toy", "resolution": {"width": 16, "height": 12}},
        "method": {"name": "copycat"},
        "bench": {"naming": "name"},
    }
    p = params.Params(tree)
    for name, value in (extra or {}).items():
        p.set(name, value)
    return evaluator.EvaluationSetup(p, tmp_path / "run")


def copy_test_views_as_renders(tmp_path, names):
    for name in names:
        image = np.asarray(Image.open(tmp_path / "data" / "toy" / "images" / name))
        save(tmp_path / "run" / "renders" / "test" / name, image)


def test_perfect_renders_score_inf_psnr(tmp_path):
    make_scene(tmp_path / "data" / "toy")
    copy_test_views_as_renders(tmp_path, ["000.png", "008.png"])
    summary, problems = evaluator.evaluate(setup_for(tmp_path))
    assert problems == []
    assert summary["views"] == 2
    assert summary["fair"] is True
    assert abs(summary["ssim"] - 1.0) < 1e-9
    assert (tmp_path / "run" / "metrics" / "per_view.csv").exists()


def test_missing_and_extra_renders_block_the_score(tmp_path):
    make_scene(tmp_path / "data" / "toy")
    copy_test_views_as_renders(tmp_path, ["000.png", "001.png"])
    summary, problems = evaluator.evaluate(setup_for(tmp_path))
    assert summary is None
    assert any("008.png" in problem for problem in problems)
    assert any("001" in problem for problem in problems)


def test_index_naming_pairs_in_sorted_test_order(tmp_path):
    make_scene(tmp_path / "data" / "toy")
    for index, name in enumerate(["000.png", "008.png"]):
        image = np.asarray(Image.open(tmp_path / "data" / "toy" / "images" / name))
        save(tmp_path / "run" / "renders" / "test" / f"{index:05d}.png", image)
    summary, problems = evaluator.evaluate(setup_for(tmp_path, {"bench.naming": "index"}))
    assert problems == []
    assert abs(summary["ssim"] - 1.0) < 1e-9


def test_wrong_resolution_and_budget_are_reported(tmp_path):
    make_scene(tmp_path / "data" / "toy")
    save(tmp_path / "run" / "renders" / "test" / "000.png", np.zeros((6, 8, 3), dtype=np.uint8))
    copy_test_views_as_renders(tmp_path, ["008.png"])
    (tmp_path / "run" / "run.json").write_text(json.dumps({"primitives": 2_000_000}))
    summary, problems = evaluator.evaluate(setup_for(tmp_path), allow_unfair=True)
    assert summary["fair"] is False
    assert summary["views"] == 1
    assert any("8x6" in problem for problem in problems)
    assert any("budget" in problem for problem in problems)


def test_mask_restricts_the_score(tmp_path):
    make_scene(tmp_path / "data" / "toy")
    copy_test_views_as_renders(tmp_path, ["000.png", "008.png"])
    render = tmp_path / "run" / "renders" / "test" / "000.png"
    image = np.asarray(Image.open(render)).copy()
    image[:, :4] = 255
    save(render, image)
    mask = np.full((12, 16), 255, dtype=np.uint8)
    mask[:, :4] = 0
    for name in NAMES:
        save(tmp_path / "data" / "toy" / "masks" / name, mask)
    summary, problems = evaluator.evaluate(setup_for(tmp_path, {"scene.masks": "masks"}))
    assert problems == []
    assert summary["masked"] is True
    assert summary["psnr"] == float("inf")


def test_report_collects_fair_runs(tmp_path):
    make_scene(tmp_path / "data" / "toy")
    copy_test_views_as_renders(tmp_path, ["000.png", "008.png"])
    evaluator.evaluate(setup_for(tmp_path))
    summaries = report.collect_summaries(tmp_path)
    report.write_table(summaries, tmp_path / "results.csv")
    lines = (tmp_path / "results.csv").read_text().splitlines()
    assert lines[0].startswith("scene,method")
    assert lines[1].startswith("toy,copycat")
