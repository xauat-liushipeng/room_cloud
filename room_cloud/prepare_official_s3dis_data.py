from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import zipfile

from room_cloud.io import save_json


@dataclass
class OfficialS3DISDataConfig:
    zip_path: str
    extract_root: str
    output_root: str
    extra_output_roots: list[str] | None = None


def _verify_extracted_root(path: Path) -> dict[str, object]:
    areas = sorted(p.name for p in path.glob("Area_*") if p.is_dir())
    alignment_files = sorted(str(p.relative_to(path)) for p in path.glob("Area_*/Area_*_alignmentAngle.txt"))
    return {
        "extracted_root": str(path),
        "area_count": len(areas),
        "areas": areas,
        "alignment_file_count": len(alignment_files),
    }


def _ensure_symlink(path: Path, target: Path) -> None:
    if path.exists() or path.is_symlink():
        if path.is_symlink():
            try:
                current_target = path.resolve(strict=True)
            except FileNotFoundError:
                current_target = None
            if current_target == target:
                return
            path.unlink()
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()
        else:
            raise RuntimeError(f"{path} exists and is not a symlink.")
    path.symlink_to(target, target_is_directory=target.is_dir())


def prepare_official_s3dis_data(
        zip_path: str,
        extract_root: str,
        output_root: str,
        extra_output_roots: list[str] | None = None) -> dict[str, object]:
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"S3DIS zip not found: {zip_path}")

    extract_root_path = Path(extract_root)
    extract_root_path.mkdir(parents=True, exist_ok=True)
    extracted_dataset_root = extract_root_path / "Stanford3dDataset_v1.2"

    if not extracted_dataset_root.exists():
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(extract_root_path)

    verification = _verify_extracted_root(extracted_dataset_root)
    if verification["area_count"] < 6:
        raise RuntimeError(
            f"S3DIS extracted structure is incomplete under {extracted_dataset_root}. "
            f"Detected {verification['area_count']} areas."
        )

    extracted_target = extracted_dataset_root.resolve()
    output_roots = [Path(output_root), *(Path(p) for p in (extra_output_roots or []))]
    linked_roots = []
    for root in output_roots:
        root.mkdir(parents=True, exist_ok=True)
        _ensure_symlink(root / "raw", extracted_target)
        _ensure_symlink(root / zip_path.name, zip_path.resolve())
        linked_roots.append(str(root))

    report = {
        "zip_path": str(zip_path),
        "extract_root": str(extract_root_path),
        "output_root": str(Path(output_root)),
        "linked_roots": linked_roots,
        "raw_path": str(Path(output_root) / "raw"),
        **verification,
    }
    save_json(Path(output_root) / "prepare_s3dis_report.json", report)
    return report
