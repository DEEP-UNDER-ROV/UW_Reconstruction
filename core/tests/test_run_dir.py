import json

from uwrecon_core import params, run_dir


def test_run_record(tmp_path):
    path = run_dir.make_run_dir(tmp_path, "d5", "t2splat", "m0", stamp="20261215-000000")
    assert path == tmp_path / "d5" / "t2splat" / "m0" / "20261215-000000"
    record = run_dir.write_provenance(path, params.Params({"a": {"b": 1}}), {"workspace": tmp_path})
    assert (path / "params_resolved.yaml").read_text().startswith("a:")
    assert json.loads((path / "provenance.json").read_text())["revisions"]["workspace"] is None
    assert record["revisions"]["workspace"] is None
