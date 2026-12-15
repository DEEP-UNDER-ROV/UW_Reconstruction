from dataclasses import dataclass
from pathlib import Path

from uwrecon_core import colmap_io

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


@dataclass
class SceneSpec:
    name: str
    root: Path
    images_dir: str
    sparse_dir: str
    depth_dir: str
    masks_dir: str
    test_every: int
    max_primitives: int
    max_principal_offset_px: float

    @classmethod
    def from_params(cls, params, data_root):
        return cls(
            name=params.require("scene.name"),
            root=Path(data_root) / params.require("scene.path"),
            images_dir=params.get("scene.images", "images"),
            sparse_dir=params.get("scene.sparse", "sparse/0"),
            depth_dir=params.get("scene.depth", ""),
            masks_dir=params.get("scene.masks", ""),
            test_every=int(params.get("scene.split.test_every", 8)),
            max_primitives=int(params.get("scene.budget.max_primitives", 1_000_000)),
            max_principal_offset_px=float(params.get("scene.check.max_principal_offset_px", 0.5)),
        )

    @property
    def images_path(self):
        return self.root / self.images_dir

    @property
    def sparse_path(self):
        return self.root / self.sparse_dir

    @property
    def masks_path(self):
        return self.root / self.masks_dir if self.masks_dir else None

    @property
    def depth_path(self):
        return self.root / self.depth_dir if self.depth_dir else None


def list_images(images_path):
    return sorted(path.name for path in Path(images_path).iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def split_names(names, test_every):
    # same rule as the 3DGS family (llffhold): sorted names, every n-th one starting at 0 is a test view
    ordered = sorted(names)
    test = [name for index, name in enumerate(ordered) if index % test_every == 0]
    train = [name for index, name in enumerate(ordered) if index % test_every != 0]
    return train, test


def principal_point_offset(camera):
    if camera.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        cx, cy = camera.params[1], camera.params[2]
    else:
        cx, cy = camera.params[2], camera.params[3]
    return cx - camera.width / 2.0, cy - camera.height / 2.0


def check_layout(spec):
    problems = []
    if not spec.images_path.is_dir():
        problems.append(f"missing images folder {spec.images_path}")
    if not spec.sparse_path.is_dir():
        problems.append(f"missing sparse model {spec.sparse_path}")
    if spec.depth_path is not None and not spec.depth_path.is_dir():
        problems.append(f"missing depth folder {spec.depth_path}")
    if spec.masks_path is not None and not spec.masks_path.is_dir():
        problems.append(f"missing masks folder {spec.masks_path}")
    if problems:
        return problems

    model = colmap_io.read_model(spec.sparse_path)
    on_disk = set(list_images(spec.images_path))
    in_model = {Path(image.name).name for image in model.images.values()}
    missing = sorted(in_model - on_disk)
    if missing:
        problems.append(f"{len(missing)} registered images not on disk, first: {missing[0]}")

    for camera in model.cameras.values():
        if camera.model not in ("PINHOLE", "SIMPLE_PINHOLE"):
            problems.append(f"camera {camera.id} is {camera.model}, splatting backends expect undistorted PINHOLE")
        dx, dy = principal_point_offset(camera)
        if max(abs(dx), abs(dy)) > spec.max_principal_offset_px:
            problems.append(
                f"camera {camera.id} principal point is off centre by ({dx:+.2f}, {dy:+.2f}) px, "
                f"FoV-only renderers ignore it; crop with center_principal_point first"
            )
    return problems
