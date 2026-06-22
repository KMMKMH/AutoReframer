import argparse
import json
from types import SimpleNamespace

from app.singleRun import main as single_run
from app.batchRun import main as batch_run
from TalkNet_ASD.utils.helpers import build_debug_log_path, tee_output_to_log


def _debug_log_path(config):
    if not config.get("debug"):
        return None

    return build_debug_log_path(
        config.get("outputDir") or "outputs",
        batch_id=config.get("batchId"),
        input_video=config.get("inputVideo"),
        ratio=config.get("ratio"),
        mode=config.get("mode") or "single",
    )


def _run_mode(args):
    if args.mode == "single":
        single_run(args)
    else:
        batch_run(args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parsed, _ = parser.parse_known_args()

    config = json.loads(parsed.config)
    args = SimpleNamespace(**config)
    log_path = _debug_log_path(config)

    if log_path is None:
        _run_mode(args)
        return

    with tee_output_to_log(log_path):
        _run_mode(args)
