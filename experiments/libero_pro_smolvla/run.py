"""Run the SmolVLA policy on the LIBERO-PRO subset from RoboHarness Table III."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections import defaultdict
from pathlib import Path
from statistics import mean
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("config.toml")
OUTPUTS = ROOT / "outputs" / "libero-pro"


def setup(config):
    from huggingface_hub import snapshot_download
    from libero import libero

    package = Path(libero.__file__).parent.resolve()
    if not package.is_relative_to(Path(sys.prefix).resolve()):
        raise ValueError(f"LIBERO was imported from outside the experiment environment: {package}")
    paths = {"bddl_files": "bddl_files", "init_files": "init_states"}
    suites = tuple(config["suites"])
    snapshot = Path(snapshot_download(
        config["dataset"],
        repo_type="dataset",
        revision=config["dataset_revision"],
        local_dir=OUTPUTS / "data",
        allow_patterns=[f"{folder}/{suite}/*" for folder in paths for suite in suites],
    ))
    for folder, key in paths.items():
        destination = Path(libero.get_libero_path(key)).resolve()
        if destination != package / folder:
            raise ValueError(f"Expected {key} inside {package}, got {destination}")
        for suite in suites:
            shutil.copytree(snapshot / folder / suite, destination / suite, dirs_exist_ok=True)

    registry = package / "benchmark"
    url = "https://raw.githubusercontent.com/Zxy-MLlab/LIBERO-PRO/"
    source = f"{url}{config['registry_revision']}/libero/libero/benchmark"
    with tempfile.TemporaryDirectory(dir=registry) as staging:
        for name in ("__init__.py", "libero_suite_task_map.py"):
            with urlopen(f"{source}/{name}", timeout=60) as response:
                code = response.read().decode("utf-8")
            if name == "__init__.py":
                # Task variants keep their original filenames when the goal changes.
                code += fr'''
import re
from pathlib import Path

for suite_name in {suites!r}:
    bddl_root = Path(get_libero_path("bddl_files")) / suite_name
    for task_name, task in task_maps[suite_name].items():
        path = bddl_root / task.bddl_file
        language = re.search(r"\(:language\s+([^)]*)\)", path.read_text())
        if language is None:
            raise ValueError(f"Missing :language in {{path}}")
        task_maps[suite_name][task_name] = task._replace(language=language[1].strip().strip('"'))
'''
            path = Path(staging) / name
            compile(code, str(path), "exec")
            path.write_text(code)
        for path in Path(staging).iterdir():
            path.replace(registry / path.name)

    from libero.libero import benchmark
    from lerobot.sim.integrations.libero import get_task_init_states

    for name, settings in config["suites"].items():
        suite = benchmark.get_benchmark(name)()
        for task_id in settings["task_ids"]:
            count = len(get_task_init_states(suite, task_id))
            if count != config["saved_states_per_task"]:
                raise ValueError(f"{name} task {task_id} has {count} initial states")
            print(name, task_id, suite.get_task(task_id).language)


def evaluate(config, output_dir, args):
    options = config["evaluator"] | {"output_dir": str(output_dir)} | args
    flags = [f"--{key}={value if isinstance(value, str) else json.dumps(value)}" for key, value in options.items()]
    subprocess.run([sys.executable, ROOT / "src" / "soma_eval.py", *flags], cwd=ROOT, check=True)


def run(config, mode):
    run_dir = Path(tempfile.mkdtemp(prefix=f"{mode}.", dir=OUTPUTS))
    shutil.copyfile(CONFIG, run_dir / CONFIG.name)
    metadata = {
        "mode": mode,
        "python": sys.version,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
        "lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
    }
    if mode == "paired":
        metadata["vlm_model_id"] = os.environ.get("SOMA_VLM_MODEL_ID")
    (run_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Outputs: {run_dir}", flush=True)

    seed_memory = run_dir / "seed-memory"
    if mode == "paired":
        evaluate(config, run_dir / "cold-start", {
            "env.task": "libero_object,libero_spatial",
            "eval.n_episodes": config["cold_start_episodes_per_task"],
            "enable_soma": True,
            "log_only": True,
            "experience_dir": str(seed_memory),
        })
        if not any(path.stat().st_size for path in seed_memory.glob("experience_db/*/metadata.jsonl")):
            raise RuntimeError(f"Cold start saved no experiences in {seed_memory}")

    episodes = 1 if mode == "smoke" else config["episodes_per_task"]
    arms = ("baseline", "harness") if mode == "paired" else ("baseline",)
    summary = {}
    for arm in arms:
        rates = defaultdict(list)
        for suite, settings in config["suites"].items():
            task_ids = settings["task_ids"][:1] if mode == "smoke" else settings["task_ids"]
            output = run_dir / arm / suite
            args = {
                "env.task": suite,
                "env.task_ids": task_ids,
                "env.episode_length": settings["episode_length"],
                "eval.n_episodes": episodes,
                "enable_soma": arm == "harness",
            }
            if arm == "harness":
                memory = run_dir / f"memory-{suite}"
                shutil.copytree(seed_memory, memory)
                args["experience_dir"] = str(memory)
            evaluate(config, output, args)
            results = json.loads((output / "eval_info.json").read_text())["per_task"]
            if [task["id"] for task in results] != sorted(task_ids):
                raise ValueError(f"Unexpected task IDs in {output}")
            for task in results:
                successes = task["metrics"]["successes"]
                if len(successes) != episodes:
                    raise ValueError(f"Unexpected episode count for task {task['id']} in {output}")
                rates[settings["perturbation"]].append(mean(successes) * 100)
            if mode == "smoke":
                break
        summary[arm] = {group: mean(values) for group, values in rates.items()}
    (run_dir / "success_percent.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("setup", "smoke", "baseline", "paired"))
    mode = parser.parse_args().mode
    if Path(sys.prefix).resolve() != (OUTPUTS / "venv").resolve():
        parser.error("Run with UV_PROJECT_ENVIRONMENT=outputs/libero-pro/venv uv run --locked")

    os.environ["LIBERO_CONFIG_PATH"] = str(OUTPUTS / "libero-config")
    os.environ.setdefault("MUJOCO_GL", "egl")
    config = tomllib.loads(CONFIG.read_text())
    if mode == "setup":
        setup(config)
    else:
        run(config, mode)


if __name__ == "__main__":
    main()
