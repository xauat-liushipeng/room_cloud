from __future__ import annotations

import argparse
import json

from room_cloud.config import load_config
from room_cloud.pipeline import run_pipeline
from room_cloud.prepare_official_spt_data import prepare_official_spt_data
from room_cloud.spt_pipeline import run_infer, run_prepare, run_train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Direction-aware segmentation for rough residential point clouds.")
    parser.add_argument(
        "command",
        choices=["run", "prepare-spt", "train-spt", "infer-spt", "prepare-official-spt-data"],
        help="Command to execute.",
    )
    parser.add_argument("--config", required=True, help="Path to the YAML config file.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "run":
        config = load_config(args.config)
        metrics = run_pipeline(config)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
    elif args.command == "prepare-spt":
        print(json.dumps(run_prepare(args.config), ensure_ascii=False, indent=2))
    elif args.command == "train-spt":
        print(json.dumps(run_train(args.config), ensure_ascii=False, indent=2))
    elif args.command == "infer-spt":
        print(json.dumps(run_infer(args.config), ensure_ascii=False, indent=2))
    elif args.command == "prepare-official-spt-data":
        from room_cloud.spt_pipeline import _load_yaml
        cfg = _load_yaml(args.config)
        report = prepare_official_spt_data(
            left_root=cfg["left_root"],
            right_root=cfg["right_root"],
            output_root=cfg["output_root"],
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
