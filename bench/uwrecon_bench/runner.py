import sys
from pathlib import Path

from uwrecon_core import backend, params, run_dir
from uwrecon_bench import evaluator, image_metrics, report

SUMMARY_COLUMNS = ["scene", "method", "views", "psnr", "ssim", "lpips_vgg", "lpips_vgg_gs", "primitives", "train_time_s"]


class RunPlan:
    def __init__(self, scene_file, method_file, resolved):
        self.scene_file = scene_file
        self.method_file = method_file
        self.resolved = resolved

    def label(self):
        return f"{self.scene_file} / {self.method_file}"


def env_selector(env):
    # a path is a prefix env (micromamba -p), anything else is an env name (-n)
    return ["-p", env] if "/" in env else ["-n", env]


def adapter_command(resolved, run_path):
    backend_name = resolved.require("method.backend")
    env = resolved.get(f"machine.envs.{backend_name}")
    if not env:
        raise ValueError(f"machine.envs.{backend_name} is not set in machine.yaml")
    return [
        *resolved.get("machine.launch_prefix", []),
        resolved.get("machine.micromamba", "micromamba"), "run", *env_selector(env),
        "python", "-m", resolved.require("method.adapter"),
        "--config_file", "params_resolved.yaml",
        "--param_dir", str(run_path),
    ]


def resolve_run(param_dir, scene_file, method_file, experiment_file, overrides):
    files = ["machine.yaml", f"datasets/{scene_file}.yaml", f"methods/{method_file}.yaml", experiment_file]
    resolved = params.load(files, param_dir)
    for name, value in resolved.get(f"experiment.overrides.{method_file}", {}).items():
        resolved.set(name, value)
    # hardware limits of this machine, e.g. offloading to the CPU on an 8 GB GPU, applied after the science settings
    for name, value in resolved.get(f"machine.method_overrides.{method_file}", {}).items():
        resolved.set(name, value)
    for setting in overrides:
        params.apply_override(resolved, setting)
    return resolved


def plan_runs(param_dir, experiment_file, overrides):
    experiment = params.load([experiment_file], param_dir)
    plans = []
    for scene_file in experiment.require("experiment.scenes"):
        for method_file in experiment.require("experiment.methods"):
            resolved = resolve_run(param_dir, scene_file, method_file, experiment_file, overrides)
            plans.append(RunPlan(scene_file, method_file, resolved))
    return plans


def make_lpips(scoring):
    if not scoring.get("bench.lpips.enable", True):
        return None
    return image_metrics.Lpips(
        nets=scoring.get("bench.lpips.nets", ["vgg", "alex"]),
        conventions=scoring.get("bench.lpips.conventions", ["official", "gs"]),
        device=scoring.get("bench.device", "cuda"),
    )


def train(plan):
    resolved = plan.resolved
    run_path = run_dir.make_run_dir(resolved.require("machine.runs_root"), resolved.require("scene.name"),
                                    resolved.require("method.name"), resolved.require("experiment.name"))
    resolved.set("run.path", str(run_path))
    workspace = resolved.require("machine.workspace")
    repos = {"workspace": workspace}
    if resolved.has(f"machine.backends.{resolved.require('method.backend')}"):
        repos["backend"] = resolved.get(f"machine.backends.{resolved.require('method.backend')}")
    run_dir.write_provenance(run_path, resolved, repos)

    print(f"=== {plan.label()} -> {run_path}")
    backend.run_logged(adapter_command(resolved, run_path), workspace, run_path / "adapter.log")
    return run_path


def score(plan, run_path, bench_file, param_dir, lpips):
    scoring = plan.resolved.merge(params.Params.from_file(Path(param_dir) / bench_file))
    if lpips is None:
        lpips = make_lpips(scoring)
    summary, problems = evaluator.evaluate(evaluator.EvaluationSetup(scoring, run_path), lpips)
    for problem in problems:
        print(f"  - {problem}", file=sys.stderr)
    return summary, lpips


def execute(plans, bench_file, param_dir):
    summaries = []
    lpips = None
    for plan in plans:
        try:
            run_path = train(plan)
        except RuntimeError as error:
            print(f"FAILED {plan.label()}: {error}", file=sys.stderr)
            continue
        summary, lpips = score(plan, run_path, bench_file, param_dir, lpips)
        if summary is not None:
            summaries.append(summary)
    if summaries:
        report.print_table(summaries, SUMMARY_COLUMNS)
    return summaries
