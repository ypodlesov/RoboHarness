# Run SmolVLA on the RoboHarness LIBERO-PRO subset

Start with one SmolVLA rollout on `libero_spatial_swap` task `0`. The comparison uses the six Position-swap and 14 Task-shift variants from RoboHarness Table III. The paper reports π₀.₅ for this table. These runs measure SmolVLA on the same subset. [RoboHarness paper, §IV and Table III](https://arxiv.org/pdf/2603.24060#page=5)

## 1. Set up the evaluator and task assets

Run from the RoboHarness root on Linux x86-64 with an NVIDIA GPU. The root [project configuration](../pyproject.toml), [Python pin](../.python-version), and [lockfile](../uv.lock) share **Python 3.13.18, LeRobot 0.7.1, PyTorch `2.14.1+cu126`, and torchvision `0.29.1+cu126`** across the source, tests, and experiment. LIBERO-PRO uses its own virtual environment because setup updates its installed LIBERO registry.

```bash
export UV_PROJECT_ENVIRONMENT=outputs/libero-pro/venv
uv sync --locked
uv run --locked python experiments/libero_pro_smolvla/run.py setup </dev/null
```

Setup downloads the four suites’ BDDL files and 50 saved initial states per task from the pinned official snapshot. It installs the pinned upstream registry and reads prompts from each BDDL file. Task-shift variants keep the original filename even when the target changes. Use the official dataset because the legacy `.pruned_init` files require PyTorch pickle loading. [Experiment configuration](../experiments/libero_pro_smolvla/config.toml) · [Upstream LIBERO-PRO setup](https://github.com/Zxy-MLlab/LIBERO-PRO#libero-pro-evaluation)

## 2. Smoke-test one episode

```bash
uv run --locked python experiments/libero_pro_smolvla/run.py smoke
```

Open the printed output directory and check `baseline/libero_spatial_swap/eval_info.json` and its video. The first run downloads the SmolVLA checkpoint, tokenizer, and simulator assets. The experiment config maps the main and wrist cameras to the checkpoint’s `camera1` and `camera2` inputs and loads the backbone from the complete checkpoint. [SmolVLA checkpoint configuration](https://huggingface.co/lerobot/smolvla_libero/blob/1611e7bf8e0769ca05e39c7604fdee32a96dd82d/config.json)

On the T4, all 20 selected tasks reset and rendered. The smoke episode reached the 220-step cap in about 22 seconds of rollout time and wrote metrics and video.

## 3. Run the comparison

| Perturbation | Suite | Task IDs | Step cap |
| --- | --- | --- | --- |
| Position | `libero_spatial_swap` | `[0,1,2,4,8]` | 220 |
| Position | `libero_object_swap` | `[0]` | 280 |
| Task | `libero_spatial_task` | `[0,1,2,3,5,6,7,8,9]` | 220 |
| Task | `libero_object_task` | `[0,2,3,5,9]` | 280 |

The task IDs are inferred from the paper’s labels and the upstream task names. The step caps are from the upstream reference evaluator. [Table III](https://arxiv.org/pdf/2603.24060#page=6) · [Task order](https://github.com/Zxy-MLlab/LIBERO-PRO/blob/eafdb809426b13153aa1e4c42d6601844217dfec/libero/libero/benchmark/libero_suite_task_map.py#L1021) · [Step caps](https://github.com/Zxy-MLlab/LIBERO-PRO#evaluation-on-openvla)

For **SmolVLA alone**, run:

```bash
uv run --locked python experiments/libero_pro_smolvla/run.py baseline
```

For **SmolVLA with and without RoboHarness**, set up the Qwen-compatible vision endpoint and SAM3 using steps 1 and 2 in the [paired experiments guide](experiments.md#3-run-the-paired-experiments). Then run:

```bash
uv run --locked python experiments/libero_pro_smolvla/run.py paired
```

The paired run seeds memory from 10 clean episodes per task on LIBERO-Object and LIBERO-Spatial. Each harness suite starts from a copy of that bank. Both arms use the same seed and saved-state order. The paper reports 199 randomized rollouts per task. This pipeline runs 199 episodes per task by cycling the 50 released states in LeRobot task order. The paper’s original rollout driver, seeded memory, and second-stage memory consolidation are unavailable in this checkout. [RoboHarness paper, §§III–IV](https://arxiv.org/pdf/2603.24060#page=5)

Each arm runs 3,980 measured episodes. At 22 seconds per rollout, that is about 24 hours per arm, plus reset, recording, and harness overhead.

## 4. Read the results

Each invocation prints a fresh run directory under `outputs/libero-pro/`. Read `success_percent.json` for the mean per-task success rates for Position and Task. Each suite’s `eval_info.json` retains per-episode successes and seeds. The run folder also contains the experiment config, Git revision, dirty status, and root lockfile digest. Keep the `cold-start/` videos with the paired run because the memory bank refers to them.
