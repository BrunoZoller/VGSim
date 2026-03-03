"""
Export side-by-side RAW vs mesh-cross-section slice comparisons for StepCylinder.

Pipeline:
1. Resolve isovalue metadata from VG Data/Isovalues.odt (if available)
2. Load or compute voxel->mm alignment transform
3. Transform STL mesh into voxel-index space
4. Export per-axis side-by-side PNG slices (non-empty only)
5. Write manifest + metrics + axis contact sheets
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import trimesh


DEFAULT_SHAPE = (1355, 1317, 1256)  # (Z, Y, X)
DEFAULT_DTYPE = "uint16"


@dataclass
class IsovalueEntry:
    dataset_id: str
    isovalues: list[float]
    median_kernel: int | None


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    data_dir = repo_root / "VG Data" / "Datapoints" / "stepCylinder"
    parser = argparse.ArgumentParser(
        description="Export side-by-side RAW vs mesh slice comparison images."
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=data_dir / "P00774_StepCylinder.raw",
        help="Path to raw volume.",
    )
    parser.add_argument(
        "--stl-path",
        type=Path,
        default=data_dir / "Mesh_all.stl",
        help="Path to STL mesh in mm coordinates.",
    )
    parser.add_argument(
        "--isovalues-odt",
        type=Path,
        default=repo_root / "VG Data" / "Isovalues.odt",
        help="Path to ODT file that contains per-dataset isovalues.",
    )
    parser.add_argument(
        "--transform-json",
        type=Path,
        default=data_dir / "alignment_transform.json",
        help="Path to alignment transform JSON (voxel index -> mm).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=data_dir / "slice_comparison",
        help="Output directory for comparison images and metadata.",
    )
    parser.add_argument(
        "--axes",
        type=str,
        default="0,1,2",
        help="Comma-separated axis indices to export (0=Z,1=Y,2=X in raw index order).",
    )
    parser.add_argument(
        "--slice-policy",
        type=str,
        choices=["non_empty"],
        default="non_empty",
        help="Slice export policy.",
    )
    parser.add_argument(
        "--mesh-view",
        type=str,
        choices=["filled_mask"],
        default="filled_mask",
        help="Mesh visualization style in right panel.",
    )
    parser.add_argument(
        "--raw-shape",
        type=str,
        default="1355,1317,1256",
        help="Raw shape as z,y,x.",
    )
    parser.add_argument(
        "--raw-dtype",
        type=str,
        default=DEFAULT_DTYPE,
        help="Raw dtype understood by numpy.",
    )
    parser.add_argument(
        "--dataset-id",
        type=str,
        default="P00774_StepCylinder",
        help="Dataset identifier used in Isovalues.odt.",
    )
    parser.add_argument(
        "--isovalue-primary",
        type=float,
        default=None,
        help="Primary isovalue. If omitted, read from Isovalues.odt or fallback to 9117.",
    )
    parser.add_argument(
        "--isovalue-secondary",
        type=float,
        default=None,
        help="Optional secondary isovalue.",
    )
    parser.add_argument(
        "--window-percentiles",
        type=str,
        default="1,99",
        help="Percentile window for grayscale visualization as lo,hi.",
    )
    parser.add_argument(
        "--max-percentile-samples",
        type=int,
        default=2_000_000,
        help="Maximum random samples used to estimate intensity window.",
    )
    parser.add_argument(
        "--contact-sheet-samples",
        type=int,
        default=12,
        help="Number of exported images sampled into per-axis contact sheets.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing PNG outputs.",
    )
    return parser.parse_args()


def parse_axes(spec: str) -> list[int]:
    axes = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        axis = int(token)
        if axis not in (0, 1, 2):
            raise ValueError(f"Axis must be in [0,1,2], got {axis}")
        axes.append(axis)
    if not axes:
        raise ValueError("At least one axis is required.")
    return sorted(set(axes))


def parse_shape(spec: str) -> tuple[int, int, int]:
    dims = tuple(int(x.strip()) for x in spec.split(","))
    if len(dims) != 3:
        raise ValueError(f"Expected exactly 3 dimensions for --raw-shape, got {spec}")
    if any(d <= 0 for d in dims):
        raise ValueError(f"All shape dimensions must be > 0, got {dims}")
    return dims  # type: ignore[return-value]


def parse_percentiles(spec: str) -> tuple[float, float]:
    lo, hi = (float(x.strip()) for x in spec.split(","))
    if not (0.0 <= lo < hi <= 100.0):
        raise ValueError(f"Invalid percentile window: ({lo}, {hi})")
    return lo, hi


def validate_raw_size(raw_path: Path, shape: tuple[int, int, int], dtype: np.dtype) -> None:
    expected = int(np.prod(shape)) * dtype.itemsize
    actual = raw_path.stat().st_size
    if actual != expected:
        raise ValueError(
            f"Raw size mismatch for {raw_path}: expected {expected} bytes, got {actual} bytes"
        )


def read_odt_text(path: Path) -> str:
    with ZipFile(path, "r") as zf:
        content = zf.read("content.xml").decode("utf-8", errors="ignore")
    text = re.sub(r"<[^>]+>", " ", content)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_isovalue_entry(odt_path: Path, dataset_id: str) -> IsovalueEntry | None:
    if not odt_path.exists():
        return None

    text = read_odt_text(odt_path)
    anchor = text.find(dataset_id)
    if anchor < 0:
        return None

    tail = text[anchor:]
    next_entry = re.search(r"\b\d+\s*-\s*P\d+_[A-Za-z0-9_]+\b", tail[1:])
    end = (anchor + 1 + next_entry.start()) if next_entry else len(text)
    block = text[anchor:end]

    kernel_match = re.search(r"[Kk]ernel\s*[-]?\s*(\d+)", block)
    kernel = int(kernel_match.group(1)) if kernel_match else None

    # Collect numbers following each "Isovalue"/"Isovalues" token.
    # Filters out tiny index markers (e.g. "Isovalue1", "Isovalue 2").
    isovalues: list[float] = []
    iso_chunks = re.finditer(
        r"[Ii]sovalue(?:s)?(.*?)(?=(?:[Ii]sovalue(?:s)?|\b\d+\s*-\s*P\d+_|$))",
        block,
    )
    for chunk in iso_chunks:
        nums = re.findall(r"\d+(?:\.\d+)?", chunk.group(1))
        for token in nums:
            value = float(token)
            if value < 100.0:
                continue
            if value not in isovalues:
                isovalues.append(value)

    return IsovalueEntry(dataset_id=dataset_id, isovalues=isovalues, median_kernel=kernel)


def ensure_transform_json(transform_json: Path) -> tuple[Path, str]:
    if transform_json.exists():
        return transform_json, "existing_json"

    repo_root = Path(__file__).resolve().parents[1]
    align_script = repo_root / "align_mesh_to_volume.py"
    if not align_script.exists():
        raise FileNotFoundError(
            f"Transform missing and alignment script not found: {align_script}"
        )

    print("alignment_transform.json not found. Running align_mesh_to_volume.py ...")
    subprocess.run([sys.executable, str(align_script)], cwd=str(repo_root), check=True)
    if not transform_json.exists():
        raise FileNotFoundError(
            f"Alignment script completed but transform file still missing: {transform_json}"
        )
    return transform_json, "computed_via_align_mesh_to_volume.py"


def load_affine_from_json(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    matrix = np.asarray(payload.get("affine_transform_4x4"), dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"Invalid affine shape in {path}: {matrix.shape}")
    return matrix


def compute_intensity_window(
    volume: np.memmap,
    p_lo: float,
    p_hi: float,
    max_samples: int = 2_000_000,
    seed: int = 123,
) -> tuple[float, float]:
    total = volume.size
    flat = volume.reshape(-1)
    if total <= max_samples:
        sample = np.asarray(flat, dtype=np.float32)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, total, size=max_samples, endpoint=False)
        sample = np.asarray(flat[idx], dtype=np.float32)
    lo, hi = np.percentile(sample, [p_lo, p_hi]).astype(np.float64)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.min(sample))
        hi = float(np.max(sample))
        if hi <= lo:
            hi = lo + 1.0
    return float(lo), float(hi)


def get_slice(volume: np.memmap, axis: int, index: int) -> np.ndarray:
    if axis == 0:
        arr = volume[index, :, :]
    elif axis == 1:
        arr = volume[:, index, :]
    elif axis == 2:
        arr = volume[:, :, index]
    else:
        raise ValueError(f"Invalid axis: {axis}")
    return np.asarray(arr)


def axis_row_col_dims(axis: int) -> tuple[int, int]:
    if axis == 0:
        return (1, 2)  # row=y, col=x
    if axis == 1:
        return (0, 2)  # row=z, col=x
    if axis == 2:
        return (0, 1)  # row=z, col=y
    raise ValueError(f"Invalid axis: {axis}")


def section_to_filled_mask(
    mesh_voxel: trimesh.Trimesh,
    axis: int,
    index: int,
    out_shape: tuple[int, int],
) -> np.ndarray:
    origin = np.zeros(3, dtype=np.float64)
    normal = np.zeros(3, dtype=np.float64)
    origin[axis] = float(index)
    normal[axis] = 1.0

    section = mesh_voxel.section(plane_origin=origin, plane_normal=normal)
    if section is None:
        return np.zeros(out_shape, dtype=np.uint8)

    row_dim, col_dim = axis_row_col_dims(axis)
    h, w = out_shape

    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)

    # Path3D.discrete yields polylines in current mesh coordinate system.
    for polyline in section.discrete:
        if polyline.shape[0] < 3:
            continue
        rows = np.clip(polyline[:, row_dim], 0.0, h - 1.0)
        cols = np.clip(polyline[:, col_dim], 0.0, w - 1.0)
        points = [(float(c), float(r)) for c, r in zip(cols, rows)]
        if len(points) >= 3:
            draw.polygon(points, fill=255, outline=255)

    return np.asarray(img, dtype=np.uint8)


def normalize_to_uint8(slice_array: np.ndarray, lo: float, hi: float) -> np.ndarray:
    arr = np.asarray(slice_array, dtype=np.float32)
    arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return (arr * 255.0).astype(np.uint8)


def stack_side_by_side(left_gray: np.ndarray, right_gray: np.ndarray) -> Image.Image:
    left = Image.fromarray(left_gray, mode="L")
    right = Image.fromarray(right_gray, mode="L")
    canvas = Image.new("L", (left.width + right.width, max(left.height, right.height)), 0)
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width, 0))
    return canvas


def dice_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> tuple[float, float]:
    a = mask_a > 0
    b = mask_b > 0
    if not a.any() and not b.any():
        return 1.0, 1.0
    inter = np.logical_and(a, b).sum()
    a_sum = a.sum()
    b_sum = b.sum()
    denom = a_sum + b_sum
    union = np.logical_or(a, b).sum()
    dice = (2.0 * inter / denom) if denom > 0 else 0.0
    iou = (inter / union) if union > 0 else 0.0
    return float(dice), float(iou)


def sampled_indices(length: int, count: int) -> list[int]:
    if length <= 0:
        return []
    n = min(length, count)
    return np.linspace(0, length - 1, n, dtype=int).tolist()


def write_contact_sheet(
    image_paths: list[Path],
    output_path: Path,
    sample_count: int = 12,
    cols: int = 4,
) -> None:
    if not image_paths:
        return

    sel = sampled_indices(len(image_paths), sample_count)
    sampled = [image_paths[i] for i in sel]
    with Image.open(sampled[0]) as first:
        first_l = first.convert("L")
        tile_w, tile_h = first_l.size

    rows = int(math.ceil(len(sampled) / cols))
    sheet = Image.new("L", (cols * tile_w, rows * tile_h), 0)
    for i, path in enumerate(sampled):
        with Image.open(path) as im:
            tile = im.convert("L")
        r = i // cols
        c = i % cols
        sheet.paste(tile, (c * tile_w, r * tile_h))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def axis_name(axis: int) -> str:
    return {0: "Z", 1: "Y", 2: "X"}[axis]


def main() -> None:
    args = parse_args()

    raw_path = args.raw_path.resolve()
    stl_path = args.stl_path.resolve()
    isovalues_odt = args.isovalues_odt.resolve()
    transform_json = args.transform_json.resolve()
    output_dir = args.output_dir.resolve()

    axes = parse_axes(args.axes)
    raw_shape = parse_shape(args.raw_shape)
    p_lo, p_hi = parse_percentiles(args.window_percentiles)

    dtype = np.dtype(args.raw_dtype)
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw file: {raw_path}")
    if not stl_path.exists():
        raise FileNotFoundError(f"Missing STL file: {stl_path}")
    validate_raw_size(raw_path, raw_shape, dtype)

    odt_entry = parse_isovalue_entry(isovalues_odt, args.dataset_id)
    default_primary = 9117.0
    default_secondary = None
    odt_kernel = None
    if odt_entry is not None:
        if odt_entry.isovalues:
            default_primary = odt_entry.isovalues[0]
            if len(odt_entry.isovalues) > 1:
                default_secondary = odt_entry.isovalues[1]
        odt_kernel = odt_entry.median_kernel

    isovalue_primary = float(args.isovalue_primary) if args.isovalue_primary is not None else float(default_primary)
    if args.isovalue_secondary is not None:
        isovalue_secondary = float(args.isovalue_secondary)
    else:
        isovalue_secondary = None if default_secondary is None else float(default_secondary)

    transform_json, transform_source = ensure_transform_json(transform_json)
    voxel_to_mm = load_affine_from_json(transform_json)
    mm_to_voxel = np.linalg.inv(voxel_to_mm)

    print(f"Loading raw memmap: {raw_path.name} shape={raw_shape} dtype={dtype}")
    volume = np.memmap(raw_path, dtype=dtype, mode="r", shape=raw_shape)

    print(f"Loading STL mesh: {stl_path.name}")
    mesh_mm = trimesh.load(str(stl_path), force="mesh")
    mesh_voxel = mesh_mm.copy()
    mesh_voxel.apply_transform(mm_to_voxel)

    mesh_bounds = mesh_voxel.bounds
    print(f"Mesh bounds in voxel index space: min={mesh_bounds[0]}, max={mesh_bounds[1]}")

    window_lo, window_hi = compute_intensity_window(
        volume, p_lo, p_hi, max_samples=args.max_percentile_samples
    )
    print(f"Intensity window [{p_lo},{p_hi}] -> [{window_lo:.3f}, {window_hi:.3f}]")

    output_dir.mkdir(parents=True, exist_ok=True)
    axis_dir_map: dict[int, Path] = {}
    for axis in axes:
        axis_dir = output_dir / f"axis{axis}_{axis_name(axis)}"
        axis_dir.mkdir(parents=True, exist_ok=True)
        axis_dir_map[axis] = axis_dir

    metrics_rows: list[dict[str, object]] = []
    manifest_axes: dict[str, dict[str, object]] = {}

    for axis in axes:
        print(f"Processing axis {axis} ({axis_name(axis)}) ...")
        axis_len = raw_shape[axis]
        b_min = int(math.floor(mesh_bounds[0, axis])) - 1
        b_max = int(math.ceil(mesh_bounds[1, axis])) + 1
        mesh_candidate_start = max(0, b_min)
        mesh_candidate_end = min(axis_len - 1, b_max)

        export_paths: list[Path] = []
        exported_indices: list[int] = []

        # Evaluate all slices only once; run mesh section only in candidate range.
        for idx in range(axis_len):
            raw_slice = get_slice(volume, axis, idx)
            raw_binary = (raw_slice >= isovalue_primary).astype(np.uint8) * 255
            raw_nonzero = int((raw_binary > 0).sum())

            in_mesh_candidate = mesh_candidate_start <= idx <= mesh_candidate_end
            if not in_mesh_candidate and raw_nonzero == 0:
                continue

            mesh_mask = np.zeros(raw_slice.shape, dtype=np.uint8)
            if in_mesh_candidate:
                mesh_mask = section_to_filled_mask(mesh_voxel, axis, idx, raw_slice.shape)
            mesh_nonzero = int((mesh_mask > 0).sum())

            if raw_nonzero == 0 and mesh_nonzero == 0:
                continue

            dice = float("nan")
            iou = float("nan")
            if raw_nonzero > 0 and mesh_nonzero > 0:
                dice, iou = dice_iou(raw_binary, mesh_mask)

            left = normalize_to_uint8(raw_slice, window_lo, window_hi)
            side_by_side = stack_side_by_side(left, mesh_mask)

            out_path = axis_dir_map[axis] / f"axis{axis}_idx{idx:05d}.png"
            if out_path.exists() and not args.overwrite:
                pass
            else:
                side_by_side.save(out_path)

            export_paths.append(out_path)
            exported_indices.append(idx)
            metrics_rows.append(
                {
                    "axis": axis,
                    "index": idx,
                    "dice": "" if math.isnan(dice) else f"{dice:.6f}",
                    "iou": "" if math.isnan(iou) else f"{iou:.6f}",
                    "raw_nonzero": raw_nonzero,
                    "mesh_nonzero": mesh_nonzero,
                }
            )

        contact_path = output_dir / f"contact_sheet_axis{axis}.png"
        write_contact_sheet(
            export_paths, contact_path, sample_count=args.contact_sheet_samples
        )

        manifest_axes[str(axis)] = {
            "axis_name": axis_name(axis),
            "total_slices": axis_len,
            "mesh_candidate_range": [mesh_candidate_start, mesh_candidate_end],
            "exported_count": len(exported_indices),
            "exported_indices": exported_indices,
            "output_dir": str(axis_dir_map[axis]),
            "contact_sheet": str(contact_path),
        }
        print(
            f"Axis {axis}: exported {len(exported_indices)} / {axis_len} slices "
            f"(mesh candidate range {mesh_candidate_start}-{mesh_candidate_end})"
        )

    metrics_path = output_dir / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["axis", "index", "dice", "iou", "raw_nonzero", "mesh_nonzero"],
        )
        writer.writeheader()
        writer.writerows(metrics_rows)

    manifest = {
        "timestamp_utc": datetime.now(tz=timezone.utc).isoformat(),
        "inputs": {
            "raw_path": str(raw_path),
            "stl_path": str(stl_path),
            "isovalues_odt": str(isovalues_odt),
            "transform_json": str(transform_json),
        },
        "settings": {
            "dataset_id": args.dataset_id,
            "raw_shape": list(raw_shape),
            "raw_dtype": str(dtype),
            "axes": axes,
            "slice_policy": args.slice_policy,
            "mesh_view": args.mesh_view,
            "window_percentiles": [p_lo, p_hi],
            "window_values": [window_lo, window_hi],
            "isovalue_primary": isovalue_primary,
            "isovalue_secondary": isovalue_secondary,
            "median_filter_kernel_from_odt": odt_kernel,
            "transform_source": transform_source,
        },
        "odt_entry": None
        if odt_entry is None
        else {
            "dataset_id": odt_entry.dataset_id,
            "isovalues": odt_entry.isovalues,
            "median_kernel": odt_entry.median_kernel,
        },
        "outputs": {
            "root_dir": str(output_dir),
            "metrics_csv": str(metrics_path),
            "axes": manifest_axes,
        },
    }

    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Saved manifest: {manifest_path}")
    print(f"Saved metrics:  {metrics_path}")
    print("Done.")


if __name__ == "__main__":
    main()
