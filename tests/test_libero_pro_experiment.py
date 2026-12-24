import json
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from experiments.libero_pro_smolvla import run


class LiberoProExperimentTest(unittest.TestCase):
    def test_paired_run_seeds_memory_and_reports_both_perturbations(self):
        config = tomllib.loads(run.CONFIG.read_text())

        def evaluate(config, output, args):
            output.mkdir(parents=True)
            if args.get("log_only"):
                memory = Path(args["experience_dir"]) / "experience_db" / "success"
                memory.mkdir(parents=True)
                (memory / "metadata.jsonl").write_text("{}\n")
                return
            harness = args["enable_soma"]
            if harness:
                memory = Path(args["experience_dir"]) / "experience_db" / "success"
                self.assertEqual((memory / "metadata.jsonl").read_text(), "{}\n")
                (memory / "metadata.jsonl").write_text("updated\n")
            results = {"per_task": [
                {"id": task_id, "metrics": {"successes": [harness] * args["eval.n_episodes"]}}
                for task_id in args["env.task_ids"]
            ]}
            (output / "eval_info.json").write_text(json.dumps(results))

        with tempfile.TemporaryDirectory() as directory:
            outputs = Path(directory)
            with (
                patch.object(run, "OUTPUTS", outputs),
                patch.object(run, "evaluate", side_effect=evaluate),
                redirect_stdout(StringIO()),
            ):
                run.run(config, "paired")
            summary, = outputs.glob("paired.*/success_percent.json")
            self.assertEqual(json.loads(summary.read_text()), {
                "baseline": {"position": 0.0, "task": 0.0},
                "harness": {"position": 100.0, "task": 100.0},
            })
