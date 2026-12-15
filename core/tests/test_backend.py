import json

import numpy as np

from uwrecon_core import backend, colmap_io, params, scene


def make_scene(root, names):
    camera = colmap_io.Camera(1, "PINHOLE", 8, 6, np.array([5.0, 5.0, 4.0, 3.0]))
    images = {i + 1: colmap_io.Image(i + 1, np.array([1.0, 0, 0, 0]), np.zeros(3), 1, name) for i, name in enumerate(names)}
    colmap_io.write_model(colmap_io.Model({1: camera}, images, {}), root / "sparse" / "0")
    p = params.Params({"scene": {"name": "toy", "path": "toy"}})
    return scene.SceneSpec.from_params(p, root.parent)


def test_upstream_names_join_groups_with_underscore():
    group = params.Params({"heartbeat": {"start_iter": 12000, "w": {"color": 0.5}}, "iterations": 30000})
    assert backend.upstream_names(group) == {"heartbeat_start_iter": 12000, "heartbeat_w_color": 0.5, "iterations": 30000}


def test_latest_iteration_dir(tmp_path):
    for name in ("ours_7000", "ours_35000", "ours_30000", "other"):
        (tmp_path / name).mkdir()
    assert backend.latest_iteration_dir(tmp_path).name == "ours_35000"


def test_export_renames_index_renders_to_view_names(tmp_path):
    names = [f"frame_{i:03d}.jpg" for i in range(10)]
    spec = make_scene(tmp_path / "toy", names)
    renders = tmp_path / "renders_index"
    renders.mkdir()
    for index in range(2):
        (renders / f"{index:05d}.png").write_bytes(bytes([index]))
    count = backend.export_test_renders(renders, spec, tmp_path / "out")
    assert count == 2
    assert (tmp_path / "out" / "frame_008.png").read_bytes() == bytes([1])


def test_write_stats_merges(tmp_path):
    backend.write_stats(tmp_path, {"train_time_s": 10})
    backend.write_stats(tmp_path, {"primitives": 5})
    assert json.loads((tmp_path / "run.json").read_text()) == {"train_time_s": 10, "primitives": 5}


def test_run_logged_writes_log(tmp_path):
    seconds = backend.run_logged(["python3", "-c", "print('hello')"], tmp_path, tmp_path / "log.txt")
    assert seconds >= 0
    assert "hello" in (tmp_path / "log.txt").read_text()

