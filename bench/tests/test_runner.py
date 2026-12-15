import json
import os
import stat
import sys
import textwrap

from uwrecon_bench import runner
import test_evaluator as toy


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text))


def make_workspace(tmp_path):
    toy.make_scene(tmp_path / "data" / "toy")
    adapters = tmp_path / "adapters"
    # stands in for a real backend: copies the test views as perfect renders
    write(adapters / "copy_adapter.py", """
        import json, shutil, sys
        from pathlib import Path
        run = Path(sys.argv[sys.argv.index("--param_dir") + 1])
        out = run / "renders" / "test"
        out.mkdir(parents=True)
        for name in ("000.png", "008.png"):
            shutil.copy2(run.parents[4] / "data" / "toy" / "images" / name, out / name)
        (run / "run.json").write_text(json.dumps({"primitives": 10, "train_time_s": 1.0}))
    """)
    fake_mamba = tmp_path / "fake_mamba"
    fake_mamba.write_text(f"#!/bin/sh\nshift 4\nPYTHONPATH={adapters} exec {sys.executable} \"$@\"\n")
    fake_mamba.chmod(fake_mamba.stat().st_mode | stat.S_IEXEC)

    config = tmp_path / "config"
    write(config / "machine.yaml", f"""
        machine:
          workspace: {tmp_path}
          data_root: {tmp_path / "data"}
          runs_root: {tmp_path / "runs"}
          micromamba: {fake_mamba}
          envs:
            copy: copy_env
          method_overrides:
            copycat:
              method.training.data_device: cpu
    """)
    write(config / "datasets" / "toy.yaml", """
        scene:
          name: toy
          path: toy
    """)
    write(config / "methods" / "copycat.yaml", """
        method:
          name: copycat
          backend: copy
          adapter: copy_adapter
    """)
    write(config / "experiments" / "check.yaml", """
        experiment:
          name: check
          scenes: [toy]
          methods: [copycat]
          overrides:
            copycat:
              method.training.iterations: 10
    """)
    write(config / "bench" / "default.yaml", """
        bench:
          lpips:
            enable: false
    """)
    return config


def test_plan_applies_method_overrides(tmp_path):
    config = make_workspace(tmp_path)
    plans = runner.plan_runs(config, "experiments/check.yaml", ["method.extra=1"])
    assert len(plans) == 1
    assert plans[0].resolved.get("method.training.iterations") == 10
    assert plans[0].resolved.get("method.extra") == 1
    assert plans[0].resolved.get("method.training.data_device") == "cpu"
    command = runner.adapter_command(plans[0].resolved, "/runs/x")
    assert command[1:4] == ["run", "-n", "copy_env"]


def test_prefix_env_uses_p():
    assert runner.env_selector("/home/taka/env") == ["-p", "/home/taka/env"]


def test_execute_trains_and_scores(tmp_path):
    config = make_workspace(tmp_path)
    plans = runner.plan_runs(config, "experiments/check.yaml", [])
    summaries = runner.execute(plans, "bench/default.yaml", config)
    assert len(summaries) == 1
    assert summaries[0]["method"] == "copycat"
    assert summaries[0]["fair"] is True
    assert summaries[0]["primitives"] == 10
    run_path = summaries[0]["run"]
    assert os.path.exists(os.path.join(run_path, "params_resolved.yaml"))
    assert json.load(open(os.path.join(run_path, "provenance.json")))["revisions"]["workspace"] is None
