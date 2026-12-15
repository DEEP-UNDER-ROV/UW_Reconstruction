import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}
MODEL_ID_BY_NAME = {name: model_id for model_id, (name, _) in CAMERA_MODELS.items()}
PARAM_COUNT_BY_NAME = {name: count for name, count in CAMERA_MODELS.values()}


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray


@dataclass
class Image:
    id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str
    xys: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    point3d_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def rotation(self):
        return qvec_to_rotation(self.qvec)

    def center(self):
        return -self.rotation().T @ self.tvec


@dataclass
class Point3D:
    id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float
    image_ids: np.ndarray
    point2d_idxs: np.ndarray


@dataclass
class Model:
    cameras: dict
    images: dict
    points3d: dict

    def images_by_name(self):
        return {image.name: image for image in self.images.values()}


def qvec_to_rotation(qvec):
    w, x, y, z = qvec
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


class _BinaryReader:
    def __init__(self, path):
        self.data = Path(path).read_bytes()
        self.offset = 0

    def read(self, fmt):
        values = struct.unpack_from("<" + fmt, self.data, self.offset)
        self.offset += struct.calcsize("<" + fmt)
        return values

    def read_string(self):
        end = self.data.index(b"\x00", self.offset)
        text = self.data[self.offset:end].decode("utf-8")
        self.offset = end + 1
        return text


def read_cameras_bin(path):
    reader = _BinaryReader(path)
    cameras = {}
    (count,) = reader.read("Q")
    for _ in range(count):
        camera_id, model_id, width, height = reader.read("iiQQ")
        model, param_count = CAMERA_MODELS[model_id]
        camera_params = np.array(reader.read("d" * param_count))
        cameras[camera_id] = Camera(camera_id, model, width, height, camera_params)
    return cameras


def read_images_bin(path):
    reader = _BinaryReader(path)
    images = {}
    (count,) = reader.read("Q")
    for _ in range(count):
        image_id, qw, qx, qy, qz, tx, ty, tz, camera_id = reader.read("idddddddi")
        name = reader.read_string()
        (point_count,) = reader.read("Q")
        flat = np.array(reader.read("ddq" * point_count)).reshape(-1, 3) if point_count else np.zeros((0, 3))
        images[image_id] = Image(
            id=image_id,
            qvec=np.array([qw, qx, qy, qz]),
            tvec=np.array([tx, ty, tz]),
            camera_id=camera_id,
            name=name,
            xys=flat[:, :2],
            point3d_ids=flat[:, 2].astype(np.int64),
        )
    return images


def read_points3d_bin(path):
    reader = _BinaryReader(path)
    points = {}
    (count,) = reader.read("Q")
    for _ in range(count):
        point_id, x, y, z, r, g, b, error = reader.read("QdddBBBd")
        (track_length,) = reader.read("Q")
        track = np.array(reader.read("ii" * track_length), dtype=np.int64).reshape(-1, 2)
        points[point_id] = Point3D(
            id=point_id,
            xyz=np.array([x, y, z]),
            rgb=np.array([r, g, b], dtype=np.uint8),
            error=error,
            image_ids=track[:, 0],
            point2d_idxs=track[:, 1],
        )
    return points


def _data_lines(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line and not line.startswith("#"):
                yield line


def read_cameras_txt(path):
    cameras = {}
    for line in _data_lines(path):
        parts = line.split()
        camera_id = int(parts[0])
        cameras[camera_id] = Camera(camera_id, parts[1], int(parts[2]), int(parts[3]),
                                    np.array([float(value) for value in parts[4:]]))
    return cameras


def read_images_txt(path):
    images = {}
    lines = list(_data_lines_keep_empty(path))
    for header, points_line in zip(lines[0::2], lines[1::2]):
        parts = header.split()
        image_id = int(parts[0])
        values = [float(value) for value in points_line.split()]
        flat = np.array(values).reshape(-1, 3) if values else np.zeros((0, 3))
        images[image_id] = Image(
            id=image_id,
            qvec=np.array([float(value) for value in parts[1:5]]),
            tvec=np.array([float(value) for value in parts[5:8]]),
            camera_id=int(parts[8]),
            name=" ".join(parts[9:]),
            xys=flat[:, :2],
            point3d_ids=flat[:, 2].astype(np.int64),
        )
    return images


def _data_lines_keep_empty(path):
    # images.txt has two lines per image and the second one is empty when the image has no points
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if not line.startswith("#"):
                yield line.strip()


def read_points3d_txt(path):
    points = {}
    for line in _data_lines(path):
        parts = line.split()
        track = np.array([int(value) for value in parts[8:]], dtype=np.int64).reshape(-1, 2)
        point_id = int(parts[0])
        points[point_id] = Point3D(
            id=point_id,
            xyz=np.array([float(value) for value in parts[1:4]]),
            rgb=np.array([int(value) for value in parts[4:7]], dtype=np.uint8),
            error=float(parts[7]),
            image_ids=track[:, 0],
            point2d_idxs=track[:, 1],
        )
    return points


def read_model(model_dir):
    model_dir = Path(model_dir)
    if (model_dir / "cameras.bin").exists():
        return Model(
            cameras=read_cameras_bin(model_dir / "cameras.bin"),
            images=read_images_bin(model_dir / "images.bin"),
            points3d=read_points3d_bin(model_dir / "points3D.bin") if (model_dir / "points3D.bin").exists() else {},
        )
    if (model_dir / "cameras.txt").exists():
        return Model(
            cameras=read_cameras_txt(model_dir / "cameras.txt"),
            images=read_images_txt(model_dir / "images.txt"),
            points3d=read_points3d_txt(model_dir / "points3D.txt") if (model_dir / "points3D.txt").exists() else {},
        )
    raise FileNotFoundError(f"no COLMAP model in {model_dir}")


def write_cameras_bin(cameras, path):
    with open(path, "wb") as stream:
        stream.write(struct.pack("<Q", len(cameras)))
        for camera in cameras.values():
            stream.write(struct.pack("<iiQQ", camera.id, MODEL_ID_BY_NAME[camera.model], camera.width, camera.height))
            stream.write(struct.pack("<" + "d" * len(camera.params), *camera.params))


def write_images_bin(images, path):
    with open(path, "wb") as stream:
        stream.write(struct.pack("<Q", len(images)))
        for image in images.values():
            stream.write(struct.pack("<idddddddi", image.id, *image.qvec, *image.tvec, image.camera_id))
            stream.write(image.name.encode("utf-8") + b"\x00")
            stream.write(struct.pack("<Q", len(image.xys)))
            for (x, y), point_id in zip(image.xys, image.point3d_ids):
                stream.write(struct.pack("<ddq", x, y, point_id))


def write_points3d_bin(points, path):
    with open(path, "wb") as stream:
        stream.write(struct.pack("<Q", len(points)))
        for point in points.values():
            stream.write(struct.pack("<QdddBBBd", point.id, *point.xyz, *point.rgb, point.error))
            stream.write(struct.pack("<Q", len(point.image_ids)))
            for image_id, point2d_idx in zip(point.image_ids, point.point2d_idxs):
                stream.write(struct.pack("<ii", image_id, point2d_idx))


def write_model(model, model_dir):
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    write_cameras_bin(model.cameras, model_dir / "cameras.bin")
    write_images_bin(model.images, model_dir / "images.bin")
    write_points3d_bin(model.points3d, model_dir / "points3D.bin")
