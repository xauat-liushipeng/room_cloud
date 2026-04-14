from __future__ import annotations

import json
from pathlib import Path

from room_cloud.io import ensure_dir


def _iter_room_dirs(layout_root: Path):
    for room_dir in sorted(layout_root.rglob("*")):
        if not room_dir.is_dir():
            continue
        txt_files = [path for path in room_dir.iterdir() if path.is_file() and path.suffix.lower() == ".txt"]
        if txt_files:
            yield room_dir, sorted(txt_files)


def prepare_official_spt_data(
    left_root: str | Path,
    right_root: str | Path,
    output_root: str | Path,
) -> dict[str, object]:
    output_root = ensure_dir(output_root)
    raw_root = ensure_dir(Path(output_root) / "raw")
    summary: dict[str, list[str]] = {"left": [], "right": []}

    for layout_name, layout_path in [("left", Path(left_root)), ("right", Path(right_root))]:
        layout_out = ensure_dir(raw_root / layout_name)
        for index, (room_dir, txt_files) in enumerate(_iter_room_dirs(layout_path)):
            room_name = f"room_{index:03d}"
            annotations_out = ensure_dir(layout_out / room_name / "Annotations")
            for txt in txt_files:
                target = annotations_out / txt.name
                if target.exists() or target.is_symlink():
                    target.unlink()
                target.symlink_to(txt.resolve())
            summary[layout_name].append(room_name)

    report_path = Path(output_root) / "roughrooms_manifest.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return {"output_root": str(output_root), "summary": summary}
