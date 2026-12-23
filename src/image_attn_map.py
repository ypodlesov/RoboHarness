"""Render before-and-after attention maps from a policy's last vision attention layer."""

from math import isqrt

import cv2
import numpy as np
from PIL import Image
import torch

from lerobot.configs import parser

from soma_eval import RoboHarnessEvalConfig, evaluate, run_cli


class AttentionComparison:
    def compare(self, policy, reset_policy, policy_input, observation, camera, raw, edited,
                raw_task, edited_task, output):
        layers = [module for name, module in policy.named_modules()
                  if "vision" in name and name.endswith("self_attn")
                  and hasattr(getattr(module, "config", None), "_attn_implementation")]
        if not layers:
            raise RuntimeError(f"No vision attention layer found for {type(policy).__name__}")
        layer = layers[-1]
        config = layer.config
        backend = config._attn_implementation
        captured = []

        def record(_layer, _args, result):
            if not captured and isinstance(result, tuple) and torch.is_tensor(result[1]):
                captured.append(result[1][0].detach().float().mean(dim=(0, 1)).cpu().numpy())

        hook = layer.register_forward_hook(record)
        config._attn_implementation = "eager"
        maps = []
        try:
            for image, prompt in ((raw, raw_task), (edited, edited_task)):
                reset_policy()
                captured.clear()
                obs = dict(observation)
                reference = obs[camera]
                height, width = reference.shape[-2:]
                resized = cv2.resize(image, (width, height))
                obs[camera] = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).to(reference) / 255
                with torch.inference_mode():
                    policy.select_action(policy_input(obs, prompt))
                if not captured:
                    raise RuntimeError(f"{type(layer).__name__} did not return attention weights")
                weights = captured[0]
                side = isqrt(weights.size)
                if side * side == weights.size - 1:
                    weights = weights[1:]
                if weights.size != side * side:
                    raise RuntimeError(f"Cannot map {weights.size} vision tokens to a square grid")
                heat = weights.reshape(side, side)
                heat = cv2.resize(heat, (image.shape[1], image.shape[0]))
                heat = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                rgb_heat = cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
                maps.append(cv2.resize(cv2.addWeighted(image, 0.55, rgb_heat, 0.45, 0), (width, height)))
        finally:
            hook.remove()
            config._attn_implementation = backend
            reset_policy()
        output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.hstack(maps)).save(output)


@parser.wrap()
def eval_main(cfg: RoboHarnessEvalConfig):
    return evaluate(cfg, attention_mode="pair")


if __name__ == "__main__":
    run_cli(eval_main)
