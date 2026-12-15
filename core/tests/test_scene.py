import numpy as np

from uwrecon_core import colmap_io, params, scene


def make_scene(root, cx=320.0, names=("a.png", "b.png")):
    (root / "images").mkdir(parents=True)
    for name in names:
        (root / "images" / name).write_bytes(b"")
    camera = colmap_io.Camera(1, "PINHOLE", 640, 360, np.array([500.0, 500.0, cx, 180.0]))
    images = {
        index + 1: colmap_io.Image(index + 1, np.array([1.0, 0, 0, 0]), np.zeros(3), 1, name)
        for index, name in enumerate(names)
    }
    colmap_io.write_model(colmap_io.Model({1: camera}, images, {}), root / "sparse" / "0")


def spec_for(data_root, path="d5"):
    p = params.Params({"scene": {"name": "d5", "path": path}})
    return scene.SceneSpec.from_params(p, data_root)


def test_split_every_eighth_from_zero():
    names = [f"{i:03d}.png" for i in range(17)]
    train, test = scene.split_names(names, 8)
    assert test == ["000.png", "008.png", "016.png"]
    assert len(train) == 14


def test_clean_scene_has_no_problems(tmp_path):
    make_scene(tmp_path / "d5")
    assert scene.check_layout(spec_for(tmp_path)) == []


def test_off_centre_principal_point_is_reported(tmp_path):
    make_scene(tmp_path / "d5", cx=323.89)
    problems = scene.check_layout(spec_for(tmp_path))
    assert any("principal point" in problem for problem in problems)


def test_missing_folders_are_reported(tmp_path):
    problems = scene.check_layout(spec_for(tmp_path, path="nothing_here"))
    assert len(problems) == 2
