import argparse
import json
from pathlib import Path

import torch

from .config import Config
from .data import generate
from .pipeline import demo, evaluate, predict, train


def main():
    parser = argparse.ArgumentParser(description="LazUnirec joint retrieval and ranking on CPU")
    parser.add_argument("--threads", type=int, default=1)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("demo", "Generate requests, train, evaluate, score and recommend"),
        ("generate", "Write a synthetic catalog and chronological requests"),
        ("train", "Fit the joint model and save a checkpoint"),
        ("evaluate", "Measure catalog HR and logged-item AUC and GAUC"),
        ("predict", "Score supplied candidates in their original order"),
        ("recommend", "Retrieve from the checkpoint catalog and rerank by CTR"),
    ):
        p = sub.add_parser(name, help=description)
        if name != "evaluate":
            p.add_argument("--output", required=True)
        if name in ("demo", "generate", "train"):
            p.add_argument("--seed", type=int, default=11)
        if name in ("demo", "train"):
            p.add_argument("--epochs", type=int, default=2)
        if name not in ("generate", "demo"):
            p.add_argument("--data", required=True)
        if name == "train":
            p.add_argument("--catalog", required=True)
            p.add_argument("--config", help="JSON overrides for the compact configuration")
        if name in ("predict", "recommend", "evaluate"):
            p.add_argument("--checkpoint", required=True)
        if name in ("evaluate", "recommend"):
            p.add_argument("--k", type=int, default=10)
        if name == "recommend":
            p.add_argument("--chunk", type=int, default=512)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if args["threads"] <= 0:
        parser.error("threads must be positive")
    torch.set_num_threads(args.pop("threads"))
    try:
        if command == "train":
            path = args.pop("config")
            args["cfg"] = (
                Config(**json.loads(Path(path).read_text(encoding="utf-8"))) if path else Config()
            )
        if command == "recommend":
            args["retrieve_k"] = args.pop("k")
        if command == "generate":
            args["directory"] = args.pop("output")
        fn = {
            "demo": demo,
            "generate": generate,
            "train": train,
            "evaluate": evaluate,
            "predict": predict,
            "recommend": predict,
        }[command]
        print(json.dumps(fn(**args), indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
