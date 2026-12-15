import numpy as np

from uwrecon_core import colmap_io


def small_model():
    camera = colmap_io.Camera(1, "PINHOLE", 640, 360, np.array([500.0, 500.0, 320.0, 180.0]))
    image = colmap_io.Image(
        id=7, qvec=np.array([1.0, 0, 0, 0]), tvec=np.array([0.1, 0.2, 0.3]), camera_id=1, name="rgb/000001.png",
        xys=np.array([[10.0, 20.0], [30.0, 40.0]]), point3d_ids=np.array([3, -1]),
    )
    point = colmap_io.Point3D(3, np.array([1.0, 2.0, 3.0]), np.array([10, 20, 30], dtype=np.uint8), 0.5,
                              np.array([7]), np.array([0]))
    return colmap_io.Model({1: camera}, {7: image}, {3: point})


def test_binary_round_trip(tmp_path):
    colmap_io.write_model(small_model(), tmp_path)
    model = colmap_io.read_model(tmp_path)
    assert model.cameras[1].model == "PINHOLE"
    assert np.allclose(model.cameras[1].params, [500, 500, 320, 180])
    image = model.images[7]
    assert image.name == "rgb/000001.png"
    assert np.allclose(image.xys, [[10, 20], [30, 40]])
    assert list(image.point3d_ids) == [3, -1]
    assert list(model.points3d[3].rgb) == [10, 20, 30]
    assert list(model.points3d[3].image_ids) == [7]


def test_text_model(tmp_path):
    (tmp_path / "cameras.txt").write_text("# header\n1 PINHOLE 640 360 500 500 320 180\n")
    (tmp_path / "images.txt").write_text(
        "# header\n"
        "1 1 0 0 0 0 0 0 1 a.png\n"
        "10 20 -1\n"
        "2 1 0 0 0 1 0 0 1 b.png\n"
        "\n"
    )
    model = colmap_io.read_model(tmp_path)
    assert sorted(model.images_by_name()) == ["a.png", "b.png"]
    assert len(model.images[2].xys) == 0
    assert np.allclose(model.images[2].center(), [-1, 0, 0])
