"""Compare policy attention before and after accepted live RoboHarness edits."""

from lerobot.configs import parser

from soma_eval import RoboHarnessEvalConfig, evaluate, run_cli


@parser.wrap()
def eval_main(cfg: RoboHarnessEvalConfig):
    return evaluate(cfg, attention_mode="live")


if __name__ == "__main__":
    run_cli(eval_main, default_soma=True)
