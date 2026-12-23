"""Evaluate the milk-and-cream-cheese LIBERO chain with timed subtask boundaries."""

from lerobot.configs import parser

from soma_eval import RoboHarnessEvalConfig, evaluate, run_cli


@parser.wrap()
def eval_main(cfg: RoboHarnessEvalConfig):
    return evaluate(cfg, timed_chain=True)


if __name__ == "__main__":
    run_cli(eval_main)
