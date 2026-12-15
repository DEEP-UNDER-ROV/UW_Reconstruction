import pytest

from uwrecon_core import params


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path.name


def test_get_set_with_dot_names():
    p = params.Params()
    p.set("method.training.heartbeat.start_iter", 12000)
    assert p.get("method.training.heartbeat.start_iter") == 12000
    assert p.get("method.training.missing", 5) == 5
    assert p.has("method.training")
    assert not p.has("method.training.heartbeat.start_iter.deeper")


def test_layers_override_in_order_and_keep_siblings(tmp_path):
    base = write(tmp_path / "base.yaml", "method:\n  training:\n    iterations: 30000\n    lr: 1e-3\n")
    over = write(tmp_path / "over.yaml", "method:\n  training:\n    iterations: 7000\n")
    p = params.load([base, over], tmp_path)
    assert p.get("method.training.iterations") == 7000
    assert p.get("method.training.lr") == pytest.approx(0.001)


def test_cli_override_types(tmp_path):
    base = write(tmp_path / "base.yaml", "a: {b: 1}\n")
    p = params.load([base], tmp_path, ["a.b=2.5", "a.c=true", "a.d=[1, 2]", "a.e=hello"])
    assert p.get("a.b") == 2.5
    assert p.get("a.c") is True
    assert p.get("a.d") == [1, 2]
    assert p.get("a.e") == "hello"


def test_bad_override_is_rejected():
    with pytest.raises(ValueError):
        params.apply_override(params.Params(), "no_equals_sign")


def test_flat_and_dump_round_trip(tmp_path):
    p = params.Params({"medium": {"beta_d": {"init": [0.3, 0.1, 0.05]}, "enable": True}})
    assert p.flat() == {"medium.beta_d.init": [0.3, 0.1, 0.05], "medium.enable": True}
    p.dump(tmp_path / "out.yaml")
    assert params.Params.from_file(tmp_path / "out.yaml").tree == p.tree


def test_require_names_the_missing_parameter():
    with pytest.raises(KeyError, match="scene.path"):
        params.Params().require("scene.path")
