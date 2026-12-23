"""Evaluate a frozen LeRobot policy with optional RoboHarness interventions."""

import base64
from contextlib import nullcontext
from dataclasses import dataclass
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from tqdm import trange

from lerobot.configs import parser
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.envs import (
    close_envs,
    descriptor_features,
    make_env,
    make_env_pre_post_processors,
    prepare_canonical_observation,
    preprocess_observation,
    validate_checkpoint,
)
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.processor import bind_relative_anchor, policy_output_to_transition, transition_to_policy_action
from lerobot.utils.constants import ACTION
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.io_utils import write_video
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import init_logging, inside_slurm

from soma_agent import SOMAAgent
from soma_control_flow import KeyStepRetryState, RollbackState, Subtask, TaskDecomposeState


CHAIN_GOALS = {
    "cream_cheese_1": "Pick up the cream cheese and place it in the basket.",
    "milk_1": "Pick up the milk and place it in the basket.",
}


@dataclass
class RoboHarnessEvalConfig(EvalPipelineConfig):
    experience_dir: Path = Path("outputs/roboharness-memory")
    enable_soma: bool | None = None
    sam3_url: str | None = None
    vlm_api_key: str | None = None
    vlm_base_url: str | None = None
    vlm_model_id: str | None = None
    object_texture: Path | None = None
    floor_texture: Path | None = None
    log_only: bool = False
    attn_raw_img: Path | None = None
    attn_soma_img: Path | None = None
    attn_raw_task: str | None = None
    attn_soma_task: str | None = None


def _texture_assets(cfg):
    assets = {}
    for key, path in (("object_texture_png_b64", cfg.object_texture), ("floor_texture_png_b64", cfg.floor_texture)):
        if path is not None:
            output = BytesIO()
            with Image.open(path) as image:
                image.convert("RGB").save(output, format="PNG")
            assets[key] = base64.b64encode(output.getvalue()).decode("ascii")
    return assets


def _agent(cfg):
    enabled = cfg.enable_soma
    if enabled is None:
        enabled = os.environ.get("ENABLE_SOMA", "false").lower() == "true"
    if not enabled:
        return None
    api_key = cfg.vlm_api_key or os.environ.get("SOMA_VLM_API_KEY") or os.environ.get("VLM_API_KEY")
    base_url = cfg.vlm_base_url or os.environ.get("SOMA_VLM_BASE_URL") or os.environ.get("VLM_BASE_URL")
    if not api_key or not base_url:
        raise ValueError("Set SOMA_VLM_API_KEY and SOMA_VLM_BASE_URL for agent-enabled evaluation")
    return SOMAAgent({
        "device": cfg.policy.device,
        "sam3_base_url": cfg.sam3_url or os.environ.get("SOMA_SAM3_URL", "http://127.0.0.1:5001"),
        "memory_dir": cfg.experience_dir / "experience_db",
        "vlm_api_key": api_key,
        "vlm_base_url": base_url,
        "model_id": cfg.vlm_model_id or os.environ.get("SOMA_VLM_MODEL_ID"),
    })


def _chain_goals(task_group, task_id):
    if task_group == "libero_soma":
        from libero.libero import benchmark

        task = benchmark.get_benchmark(task_group)().get_task(task_id)
        if task.name == "soma_chain_step_challenge":
            return CHAIN_GOALS
    return {}


def rollout(env, policy, preprocessor, postprocessor, env_preprocessor, env_postprocessor, *, seed, goals,
            videos_dir, episode, max_steps=None, agent=None, log_only=False, timed_chain=False,
            attention=None, image_pair=None, assets=None):
    def reset_policy():
        policy.reset()
        preprocessor.reset()
        postprocessor.reset()
        env_preprocessor.reset()
        env_postprocessor.reset()

    def policy_input(obs, prompt):
        return preprocessor(env_preprocessor({**obs, "task": [prompt]}))

    reset_policy()
    bind_relative_anchor(policy, preprocessor)
    observation, _ = env.reset(seed=[seed])
    task = env.call("task_description")[0]
    logging.info("Current task: %s", task)
    prepare = prepare_canonical_observation if env.metadata.get("canonical_observations") else preprocess_observation
    frames = [env.call("render")[0]] if videos_dir else []
    context = agent.init_episode(env.call("render")[0], task) if agent else {}
    if goals:
        context["subtask_goals"] = goals
    chain = TaskDecomposeState([Subtask(goal, desc) for goal, desc in goals.items()] if timed_chain else [])
    retry = KeyStepRetryState()
    rollback = RollbackState()
    accumulated = np.zeros(env.action_space.shape, dtype=np.float32)
    actions_this_subtask = 0
    refined_task = task
    rewards = []
    completed_subtasks = []
    stage_prompt = None
    success = False
    horizon = env.call("_max_episode_steps")[0]
    if max_steps is not None:
        horizon = min(horizon, max_steps)
    debug_dir = videos_dir / "soma_debug" / f"episode_{episode}" if videos_dir else None

    for step in trange(horizon, desc="Rollout", leave=False, disable=inside_slurm()):
        obs = prepare(observation)
        camera = next(key for key in obs if key.startswith("observation.images."))
        prompt = (stage_prompt or chain.current.desc) if chain.current else refined_task

        if image_pair is not None and step == 0 and debug_dir is not None:
            raw, edited, raw_task, edited_task = image_pair
            attention.compare(policy, reset_policy, policy_input, obs, camera, raw, edited,
                              raw_task, edited_task, debug_dir / "attention_comparison.jpg")

        if agent and not log_only and not rollback.active and step % 10 == 0:
            raw = obs[camera][0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
            edited, rewritten, flags = agent.step(raw, prompt, step, context)
            if not timed_chain and chain.update_from_control_flags(flags, goals):
                retry.reset()
                actions_this_subtask = 0
                reset_policy()
                rewritten = chain.current.desc
            if isinstance(rewritten, str) and rewritten.strip() and rewritten != prompt:
                if chain.current:
                    stage_prompt = rewritten
                else:
                    refined_task = rewritten
                reset_policy()
            next_prompt = (stage_prompt or chain.current.desc) if chain.current else refined_task
            if flags.get("image_modified"):
                edited_tensor = torch.from_numpy(edited).permute(2, 0, 1).unsqueeze(0)
                obs[camera] = edited_tensor.to(device=obs[camera].device, dtype=torch.float32) / 255
                reset_policy()
                if debug_dir is not None:
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(raw).save(debug_dir / f"step_{step:03d}_original.jpg")
                    Image.fromarray(edited).save(debug_dir / f"step_{step:03d}_modified.jpg")
                    if attention is not None and image_pair is None:
                        attention.compare(policy, reset_policy, policy_input, obs, camera, raw, edited,
                                          prompt, next_prompt, debug_dir / f"step_{step:03d}_compare.jpg")
            prompt = next_prompt
            retry.update_from_control_flags(flags)
            if flags.get("encore") and actions_this_subtask:
                rollback.start_from_accumulated(accumulated, reverse_steps=40, buffer_steps=20, reason="Encore")
                accumulated.fill(0)
                reset_policy()

        if rollback.active:
            action = rollback.step_action(env.num_envs)
            if not rollback.active:
                reset_policy()
        else:
            with torch.inference_mode():
                output = policy.select_action(policy_input(obs, prompt))
                action = transition_to_policy_action(policy_output_to_transition(output))
                action = postprocessor(action)
                action = env_postprocessor({ACTION: action})[ACTION].cpu().numpy()
            accumulated += action
            actions_this_subtask += 1

        observation, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward[0]))
        if videos_dir:
            frames.append(env.call("render")[0])
        success = bool(info["is_success"][0])
        metrics = info.get("metrics", {})
        if chain.current and not rollback.active:
            stage = chain.current
            timed_out = timed_chain and actions_this_subtask >= stage.max_steps
            if chain.maybe_advance(metrics, timed_out=timed_out or success):
                achieved = bool(np.asarray(metrics.get(f"subtask_{stage.goal}", False)).any())
                completed_subtasks.append({"goal": stage.goal, "success": achieved, "step": step + 1})
                retry.reset()
                if chain.current and not (terminated[0] or truncated[0]) and actions_this_subtask:
                    rollback.start_from_accumulated(accumulated, reverse_steps=40, buffer_steps=15, reason="Subtask switch")
                    accumulated.fill(0)
                actions_this_subtask = 0
                stage_prompt = None
                reset_policy()
        if terminated[0] or truncated[0]:
            break
        if timed_chain and chain.current is None:
            break
        if not rollback.active and retry.should_trigger(step=step + 1, success_any=success):
            retry.mark_triggered()
            rollback.start_from_accumulated(accumulated, reverse_steps=50, reason="Key-step retry")
            accumulated.fill(0)
            reset_policy()

    result = {"success": success, "sum_reward": sum(rewards), "max_reward": max(rewards),
              "steps": len(rewards), "seed": seed, "task": task, "subtasks": completed_subtasks}
    if videos_dir:
        videos_dir.mkdir(parents=True, exist_ok=True)
        video = videos_dir / f"eval_episode_{episode}.mp4"
        keyframe = videos_dir / "frame_finish" / f"eval_episode_{episode}_key.jpg"
        keyframe.parent.mkdir(exist_ok=True)
        write_video(video, frames, env.metadata["render_fps"])
        Image.fromarray(frames[-1]).save(keyframe)
        result.update(video_path=str(video), frame_path=str(keyframe))
        if agent:
            agent.finish_episode(str(video), str(keyframe), task, success, **({"assets": assets} if success and assets else {}))
    return result


def _summary(episodes):
    return {
        "avg_reward": float(np.mean([ep["sum_reward"] for ep in episodes])),
        "success_rate": float(np.mean([ep["success"] for ep in episodes]) * 100),
    }


def evaluate(cfg: RoboHarnessEvalConfig, *, timed_chain=False, attention_mode=None):
    init_logging()
    if cfg.eval.batch_size not in (0, 1) or cfg.env.max_parallel_tasks != 1:
        raise ValueError("The RoboHarness evaluator uses one environment and one task at a time")
    if timed_chain and (cfg.env.task != "libero_soma" or cfg.env.task_ids != [4]):
        raise ValueError("Timed chaining requires --env.task=libero_soma --env.task_ids='[4]'")
    if cfg.eval.recording:
        raise ValueError("Use lerobot-eval for LeRobot dataset recording")
    set_seed(cfg.seed)
    device = get_safe_torch_device(cfg.policy.device)
    assets = _texture_assets(cfg)
    attention = image_pair = None
    if attention_mode:
        from image_attn_map import AttentionComparison

        attention = AttentionComparison()
        if attention_mode == "pair":
            if not all((cfg.attn_raw_img, cfg.attn_soma_img, cfg.attn_raw_task, cfg.attn_soma_task)):
                raise ValueError("Supply all four --attn_raw_img, --attn_soma_img, --attn_raw_task, --attn_soma_task arguments")
            with Image.open(cfg.attn_raw_img) as raw, Image.open(cfg.attn_soma_img) as edited:
                image_pair = (np.asarray(raw.convert("RGB")), np.asarray(edited.convert("RGB")),
                              cfg.attn_raw_task, cfg.attn_soma_task)

    agent = _agent(cfg)
    if attention_mode == "live" and (agent is None or cfg.log_only):
        raise ValueError("Live attention comparisons require agent interventions")
    envs = {}
    try:
        envs = make_env(cfg.env, n_envs=1, use_async_envs=cfg.eval.use_async_envs)
        env_preprocessor, env_postprocessor = make_env_pre_post_processors(cfg.env, cfg.policy)
        descriptor = next(env for tasks in envs.values() for env in tasks.values()).descriptor
        cfg.env.features = descriptor_features(descriptor)
        validate_checkpoint(descriptor, cfg.policy, cfg.rename_map,
                            env_preprocessor=env_preprocessor, env_postprocessor=env_postprocessor)
        policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env, rename_map=cfg.rename_map).eval()
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=cfg.policy, pretrained_path=cfg.policy.pretrained_path,
            pretrained_revision=cfg.policy.pretrained_revision,
            preprocessor_overrides={
                "device_processor": {"device": str(policy.config.device)},
                "rename_observations_processor": {"rename_map": cfg.rename_map},
            },
        )
        output = Path(cfg.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        per_task = []
        grouped = {}
        with torch.no_grad(), torch.autocast(device.type) if cfg.policy.use_amp else nullcontext():
            for group, tasks in envs.items():
                grouped[group] = []
                for task_id, env in tasks.items():
                    goals = _chain_goals(group, task_id)
                    episodes = []
                    for index in range(cfg.eval.n_episodes):
                        seed = None if cfg.seed is None else cfg.seed + index
                        video_dir = output / "videos" / f"{group}_{task_id}" if index < 10 else None
                        episodes.append(rollout(
                            env, policy, preprocessor, postprocessor, env_preprocessor, env_postprocessor,
                            seed=seed, goals=goals, videos_dir=video_dir, episode=index,
                            max_steps=cfg.eval.max_episode_steps, agent=agent, log_only=cfg.log_only,
                            timed_chain=timed_chain, attention=attention, image_pair=image_pair, assets=assets,
                        ))
                    grouped[group].extend(episodes)
                    media = [{"episode_ix": i, "success": ep["success"], "video_path": ep["video_path"],
                              "frame_path": ep["frame_path"]} for i, ep in enumerate(episodes) if "video_path" in ep]
                    per_task.append({"group": group, "id": task_id, "metrics": {
                        "successes": [ep["success"] for ep in episodes],
                        "sum_rewards": [ep["sum_reward"] for ep in episodes],
                        "max_rewards": [ep["max_reward"] for ep in episodes],
                        "video_paths": [item["video_path"] for item in media],
                        "episode_media": media, "per_episode": episodes,
                    }})
        results = {"per_task": per_task, "per_group": {name: _summary(episodes) for name, episodes in grouped.items()},
                   "overall": _summary([episode for episodes in grouped.values() for episode in episodes])}
        (output / "eval_info.json").write_text(json.dumps(results, indent=2))
        logging.info("Overall results: %s", results["overall"])
        return results
    finally:
        try:
            close_envs(envs)
        finally:
            if agent:
                agent.wait_until_done()


@parser.wrap()
def eval_main(cfg: RoboHarnessEvalConfig):
    return evaluate(cfg)


def run_cli(main, *, default_soma=False):
    args = ["--enable_soma=true" if arg == "--enable_soma" else arg for arg in sys.argv[1:]]
    if default_soma and "ENABLE_SOMA" not in os.environ and not any(arg.startswith("--enable_soma") for arg in args):
        args.append("--enable_soma=true")
    sys.argv[1:] = args
    main()


if __name__ == "__main__":
    run_cli(eval_main)
