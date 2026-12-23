# RoboHarness experiments and code map

## 1. Set up the evaluator

Use **Python 3.13, LeRobot 0.7.1, PyTorch `2.14.1+cu126`, and torchvision `0.29.1+cu126`**. The wheels supply the CUDA 12.6 runtime. The T4 checks used driver 550.54.15 with the CUDA 12.4 host toolkit through CUDA 12.x minor-version compatibility. Run from a shell with access to the GPU and use EGL for headless rendering. [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html), [LeRobot 0.7.1 LIBERO guide](https://huggingface.co/docs/lerobot/v0.7.1/libero)

```bash
uv venv --python 3.13 outputs/lerobot071-venv
source outputs/lerobot071-venv/bin/activate
uv pip install --link-mode=copy --torch-backend=cu126 'torch==2.14.1+cu126' \
  'torchvision==0.29.1+cu126' 'lerobot[libero,smolvla,evaluation]==0.7.1' \
  'hf-libero==0.1.6' openai
python -c 'import torch; x = torch.ones(1, device="cuda"); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), x.item())'

export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH="$PWD/outputs/libero-config-071"
python -c 'from libero.libero import get_libero_path' </dev/null
common=(
  --policy.path=lerobot/smolvla_libero --policy.device=cuda --policy.use_amp=false
  --policy.load_vlm_weights=false
  --env.type=libero --env.max_parallel_tasks=1
  --env.observation_height=256 --env.observation_width=256
  --eval.batch_size=1 --eval.n_episodes=1 --eval.use_async_envs=false --seed=1000
  '--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}'
)
python src/soma_eval.py "${common[@]}" --enable_soma=false \
  --env.task=libero_spatial --env.task_ids='[0]' --output_dir=outputs/t4-smoke
```

Check `outputs/t4-smoke/eval_info.json` and the video. The first run fetches the checkpoint and simulator assets. `--policy.load_vlm_weights=false` skips separate BF16 backbone initialization. The complete checkpoint supplies the backbone weights. These policy flags and camera names apply to the SmolVLA checkpoint above. For π₀ or π₀.₅, install the `pi` extra on LeRobot 0.7.1 and use the selected checkpoint's policy flags and camera names. [SmolVLA preprocessor](https://huggingface.co/lerobot/smolvla_libero/blob/main/policy_preprocessor.json), [LIBERO assets](https://huggingface.co/datasets/lerobot/libero-assets), [π₀ checkpoint](https://huggingface.co/lerobot/pi0_libero_base), [π₀.₅ checkpoint](https://huggingface.co/lerobot/pi05_libero_base)

If the verification environment still exists, use `source /tmp/roboharness-modern/venv313/bin/activate`, `export HF_HOME=/tmp/roboharness-verify/hf`, and set `--policy.path=/tmp/roboharness-verify/models/smolvla` in `common` to reuse the cached assets and checkpoint.

## 2. Install the custom LIBERO tasks

From the repo root, copy the benchmark overlay into the experiment environment. It registers the RedBowl asset, reads the actual BDDL language prompts and `.init` files, and exposes separate goal-completion metrics for the chaining task.

```bash
libero_pkg=$(python -c 'import libero.libero as m; from pathlib import Path; print(Path(m.__file__).parent)')
bddl_dir=$(python -c 'from libero.libero import get_libero_path; print(get_libero_path("bddl_files"))')
init_dir=$(python -c 'from libero.libero import get_libero_path; print(get_libero_path("init_states"))')
cp --remove-destination libero-modified/benchmark/{__init__.py,libero_suite_task_map.py,soma_tasks.py} "$libero_pkg/benchmark/"
cp -r libero-modified/bddl_files/libero_soma "$bddl_dir/"
cp -r libero-modified/init_files/libero_soma "$init_dir/"
python -c 'from libero.libero import benchmark; print(*enumerate(benchmark.get_benchmark("libero_soma")().get_task_names()), sep="\n")'
```

| Task ID | Variant |
| --- | --- |
| 0 | Visual origin |
| 1 | Visual challenge |
| 2 | Clutter removal |
| 3 | Noisy prompt |
| 4 | Milk and cream cheese chaining |

The SmolVLA and π₀ visual variants and the π₀ prompt variant are available as assets. Select them in `libero_suite_task_map.py` to include them in the suite. [Task list](../libero-modified/benchmark/libero_suite_task_map.py#L142)

## 3. Run the paired experiments

1. Export `SOMA_VLM_API_KEY`, `SOMA_VLM_BASE_URL`, and `SOMA_VLM_MODEL_ID` for an OpenAI-compatible vision endpoint. The agent sends task text and images to that endpoint.
2. Start SAM3 in its own Python environment on a compatible Ampere-or-newer GPU. In that environment, install the upstream SAM3 package and add `flask flask-cors opencv-python-headless` with `python -m pip install`. The evaluator connects to `http://127.0.0.1:5001` by default. Set `SOMA_SAM3_URL` or `--sam3_url` for a different endpoint. For a remote host, start the service there and run `ssh -N -L 5001:127.0.0.1:5001 sam3-host` on the evaluator host. Run the health and image checks from the evaluator host. [SAM3 installation and checkpoint](https://github.com/facebookresearch/sam3#installation)

   ```bash
   python src/sam3_service.py --host 127.0.0.1 --port 5001 --device cuda \
     --sam3_weight_path=/path/to/sam3.pt --vlm_api_key ''
   ```

   ```bash
   curl -fsS "${SOMA_SAM3_URL:-http://127.0.0.1:5001}/health"
   python src/test_sam3_mcp_tools.py --sam3_url "${SOMA_SAM3_URL:-http://127.0.0.1:5001}" \
     --image docs/distractor/original.jpg \
     --target 'bowl at the center' --distractor 'bowl on the far left'
   ```

3. Run the same custom task twice using the same seed, setup, and checkpoint. Check `RAG: Found`, `tool_chain=`, the original and modified frames under `soma_debug/`, and the episode results in `eval_info.json`.

   ```bash
   python src/soma_eval.py --enable_soma=false "${common[@]}" \
     --env.task=libero_soma --env.task_ids='[2]' --output_dir=outputs/clutter-baseline
   python src/soma_eval.py --enable_soma "${common[@]}" \
     --env.task=libero_soma --env.task_ids='[2]' --output_dir=outputs/clutter-harness \
     --experience_dir=outputs/roboharness-memory
   ```

Keep batch size and task parallelism at one for the harness. The first agent-enabled run also downloads the CLIP and MiniLM checkpoints. A fresh experience bank starts empty. Use `--enable_soma --log_only=true --env.task=libero_object,libero_spatial` to seed it with unmodified clean rollouts and then reuse `--experience_dir`. Diagnosis still uses the VLM. The evaluator retains a video and attempts a diagnosis for the first ten episodes per task. Run one evaluator per experience directory and use a fresh `--output_dir` for each run so the bank's video paths keep pointing to the recorded episodes. Pass `--object_texture=/path/to/crop.png` or `--floor_texture=/path/to/crop.png` to attach reference textures to new successful memories for later replacement trials.

## 4. Run chaining, attention, and the ablation

- **Timed chaining.** The two prompts match the milk and cream cheese goals in the BDDL. The controller polls each goal and can transition before the overall task terminates. Use `soma_eval.py --enable_soma` on the same scene to test VLM-driven decomposition.

  ```bash
  python src/chain_step_eval.py "${common[@]}" --enable_soma=false \
    --env.task=libero_soma --env.task_ids='[4]' --env.episode_length=900 \
    --output_dir=outputs/timed-chain
  ```

- **Attention.** Capture vision self-attention for the raw and edited inputs in separate policy passes with cleared action caches. Static comparisons require both images and both prompts. Live comparisons run whenever the agent accepts a visual edit. Heatmaps are written in the episode's `soma_debug` directory.

  ```bash
  python src/image_attn_map.py "${common[@]}" --enable_soma=false \
    --env.task=libero_spatial --env.task_ids='[0]' --eval.max_episode_steps=1 \
    --attn_raw_img=docs/visual/original.jpg --attn_soma_img=docs/visual/modified.jpg \
    --attn_raw_task='Pick up the red bowl and place it on the plate.' \
    --attn_soma_task='Pick up the highlighted bowl and place it on the plate.' \
    --output_dir=outputs/attention
  python src/tool_attn_score_eval.py "${common[@]}" \
    --env.task=libero_soma --env.task_ids='[2]' --output_dir=outputs/live-attention
  ```

- **Qualitative RAG ablation.** Uses the VLM settings above, the four original frames under `docs/`, and canned No/Limited/Rich RAG contexts. The command writes scores and sample plans.

  ```bash
  python src/RAG_ablation_study.py --iterations=1 --output=outputs/rag-ablation.json
  ```

## Verified scope

- The SmolVLA stock LIBERO baseline succeeded at seed `1000` and saved a video. All five custom scenes reset and rendered on the T4.
- The timed-chain run placed the cream cheese at step 165, switched to the milk prompt, and timed out on milk at step 501. Inspect `per_task[].metrics.per_episode[].subtasks` in `eval_info.json` for both results.
- The static attention comparison generated a heatmap. The live intervention used the published CLIP and MiniLM weights on the T4 and local test servers for Qwen and SAM3. It retrieved from both memory partitions, generated a heatmap, and saved a failure diagnosis. The RAG ablation used simulated VLM responses.
- `python -m unittest discover -s tests` checks subtask transitions, retry handling, and concurrent memory writes. Live Qwen and SAM3 services and the π₀/π₀.₅ backbones still need verification.

The paper's full results also require the second-stage memory consolidation, the original seeded bank, and the LIBERO-PRO experiment driver. Each included custom task has 50 saved initial states, which LeRobot cycles. The paper uses 199 randomized rollouts per task. [Paper, §§III–IV](https://arxiv.org/pdf/2603.24060#page=5), [LIBERO-PRO upstream](https://github.com/lichao-sun/LIBERO-PRO)

## Paper-to-code map

| File | What it implements |
| --- | --- |
| [src/soma_eval.py](../src/soma_eval.py) | Shared LeRobot rollout, configuration, observation/task injection, success metrics, videos, and agent switches. |
| [src/soma_agent.py](../src/soma_agent.py) | Agent wiring, episode-level retrieval, and a serialized background diagnosis writer. |
| [src/soma_encoder.py](../src/soma_encoder.py) | Weighted CLIP image, MiniLM text, and task-hash features. The memory vector has 1,168 values. |
| [src/soma_memory.py](../src/soma_memory.py) | Separate success/failure vectors, JSONL metadata, and cosine retrieval. |
| [src/soma_vlm.py](../src/soma_vlm.py) | Qwen-compatible planning, prompt rewriting, tool parameters, and success/failure diagnosis. |
| [src/soma_perception.py](../src/soma_perception.py) | Retrieval context, tool dispatch, visual verification, and control flags. |
| [src/soma_tools.py](../src/soma_tools.py), [src/sam3_service.py](../src/sam3_service.py) | HTTP client and SAM3 server for masks, highlighting, texture replacement, and distractor removal. |
| [src/soma_control_flow.py](../src/soma_control_flow.py), [src/chain_step_eval.py](../src/chain_step_eval.py) | Encore reverse actions, timeout and retry state, goal-based subtask progression, and the timed-chain entry point. |
| [src/soma_logger.py](../src/soma_logger.py) | Stage-one diagnosis, video frame sampling, and experience insertion. |
| [src/RAG_ablation_study.py](../src/RAG_ablation_study.py) | VLM-scored plans against canned memory contexts. |
| [src/image_attn_map.py](../src/image_attn_map.py), [src/tool_attn_score_eval.py](../src/tool_attn_score_eval.py) | Static and live A/B attention capture. |
| [src/test_sam3_mcp_tools.py](../src/test_sam3_mcp_tools.py) | Manual SAM3 service and visual-edit check. |
| [libero-modified/benchmark/__init__.py](../libero-modified/benchmark/__init__.py), [libero_suite_task_map.py](../libero-modified/benchmark/libero_suite_task_map.py) | Registers `libero_soma` and defines its task IDs and asset paths. |
| [libero-modified/benchmark/soma_tasks.py](../libero-modified/benchmark/soma_tasks.py) | Registers RedBowl and exposes a completion flag for each chaining goal. |
| [libero-modified/bddl_files/libero_soma/](../libero-modified/bddl_files/libero_soma/), [libero-modified/init_files/libero_soma/](../libero-modified/init_files/libero_soma/) | Custom prompts, scene geometry, goal predicates, and initial states. |
| [libero-modified/sample_init_states.py](../libero-modified/sample_init_states.py) | Samples and saves simulator starting states. |
