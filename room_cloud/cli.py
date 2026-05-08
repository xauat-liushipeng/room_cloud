from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from room_cloud.config import load_config
from room_cloud.official_spt_infer_las import run_infer_official_spt_las
from room_cloud.official_spt_visualize import run_visualize_official_spt
from room_cloud.pipeline import run_pipeline
from room_cloud.prepare_official_s3dis_data import prepare_official_s3dis_data
from room_cloud.prepare_official_spt_data import prepare_official_spt_data


def _load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Point-cloud processing utilities for rough residential rooms.")
    parser.add_argument(
        "command",
        choices=["run", "prepare-official-spt-data", "prepare-official-s3dis-data", "visualize-official-spt", "infer-official-spt-las"],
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
    elif args.command == "prepare-official-spt-data":
        cfg = _load_yaml(args.config)
        report = prepare_official_spt_data(
            left_root=cfg["left_root"],
            right_root=cfg["right_root"],
            output_root=cfg["output_root"],
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.command == "prepare-official-s3dis-data":
        cfg = _load_yaml(args.config)
        report = prepare_official_s3dis_data(
            zip_path=cfg["zip_path"],
            extract_root=cfg["extract_root"],
            output_root=cfg["output_root"],
            extra_output_roots=cfg.get("extra_output_roots"),
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.command == "visualize-official-spt":
        print(json.dumps(run_visualize_official_spt(args.config), ensure_ascii=False, indent=2))
    elif args.command == "infer-official-spt-las":
        print(json.dumps(run_infer_official_spt_las(args.config), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
