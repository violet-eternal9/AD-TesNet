#!/usr/bin/env python3
"""Audit image integrity and cross-split duplicates for RSI-CB256 and NWPU.

The script reads existing filename-level manifests and never modifies source
images or split assignments. It writes a machine-readable JSON report and a
CSV containing cross-split perceptual-hash candidates for manual inspection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("ADTESNET_DATA_ROOT", REPOSITORY_ROOT / "data"))
DEFAULT_REPORT_DIR = REPOSITORY_ROOT / "outputs" / "dataset_integrity"
VALID_SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class AuditSpec:
    name: str
    dataset_root: Path
    manifest: Path
    nominal_size: tuple[int, int]


DEFAULT_SPECS = (
    AuditSpec(
        "RSI-CB256-seed42",
        DATA_ROOT / "RSI-CB256",
        PACKAGE_ROOT / "manifests/rsi-cb256/manifest.csv",
        (256, 256),
    ),
    AuditSpec(
        "NWPU-RESISC45-seed42",
        DATA_ROOT / "NWPU-RESISC45",
        PACKAGE_ROOT / "manifests/nwpu-resisc45/20pct-seed42/manifest.csv",
        (256, 256),
    ),
    AuditSpec(
        "NWPU-RESISC45-seed123",
        DATA_ROOT / "NWPU-RESISC45",
        PACKAGE_ROOT / "manifests/nwpu-resisc45/20pct-seed123/manifest.csv",
        (256, 256),
    ),
    AuditSpec(
        "NWPU-RESISC45-seed2024",
        DATA_ROOT / "NWPU-RESISC45",
        PACKAGE_ROOT / "manifests/nwpu-resisc45/20pct-seed2024/manifest.csv",
        (256, 256),
    ),
)


def dct_matrix(size: int) -> np.ndarray:
    """Return the unnormalized DCT-II matrix used by scipy.fftpack.dct."""
    samples = np.arange(size, dtype=np.float64) + 0.5
    frequencies = np.arange(size, dtype=np.float64)[:, None]
    return 2.0 * np.cos(math.pi * frequencies * samples / size)


DCT_32 = dct_matrix(32)


def perceptual_hash(image: Image.Image) -> int:
    """Compute the conventional 64-bit pHash (32px DCT, 8x8 low band)."""
    gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)
    low_frequency = (DCT_32 @ pixels @ DCT_32.T)[:8, :8]
    bits = low_frequency > np.median(low_frequency)
    value = 0
    for bit in bits.ravel():
        value = (value << 1) | int(bit)
    return value


def md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(item: tuple[str, Path]) -> dict:
    relative_path, absolute_path = item
    result = {
        "path": relative_path,
        "readable": False,
        "error": None,
        "width": None,
        "height": None,
        "mode": None,
        "bands": None,
        "md5": None,
        "phash": None,
    }
    try:
        with Image.open(absolute_path) as image:
            image.verify()
        with Image.open(absolute_path) as image:
            image.load()
            result["width"], result["height"] = image.size
            result["mode"] = image.mode
            result["bands"] = list(image.getbands())
            result["phash"] = f"{perceptual_hash(image):016x}"
        result["md5"] = md5_file(absolute_path)
        result["readable"] = True
    except Exception as exc:  # Report malformed files without aborting the audit.
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def read_manifest(path: Path) -> tuple[list[dict], dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    required = {"path", "split"}
    missing_columns = sorted(required - set(rows[0] if rows else ()))
    paths = [row.get("path", "") for row in rows]
    invalid_splits = sorted({row.get("split", "") for row in rows} - set(VALID_SPLITS))
    diagnostics = {
        "rows": len(rows),
        "missing_columns": missing_columns,
        "duplicate_path_rows": len(paths) - len(set(paths)),
        "invalid_splits": invalid_splits,
    }
    if missing_columns:
        raise ValueError(f"{path} lacks columns: {', '.join(missing_columns)}")
    if diagnostics["duplicate_path_rows"]:
        raise ValueError(f"{path} contains duplicate path rows")
    if invalid_splits:
        raise ValueError(f"{path} contains invalid splits: {invalid_splits}")
    return rows, diagnostics


class BKTree:
    """BK-tree over integer hashes with payload lists for hash collisions."""

    def __init__(self) -> None:
        self.root: dict | None = None

    def add(self, value: int, payload: dict) -> None:
        if self.root is None:
            self.root = {"value": value, "payloads": [payload], "children": {}}
            return
        node = self.root
        while True:
            distance = (value ^ node["value"]).bit_count()
            if distance == 0:
                node["payloads"].append(payload)
                return
            child = node["children"].get(distance)
            if child is None:
                node["children"][distance] = {
                    "value": value,
                    "payloads": [payload],
                    "children": {},
                }
                return
            node = child

    def query(self, value: int, radius: int) -> Iterable[tuple[int, dict]]:
        if self.root is None:
            return
        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = (value ^ node["value"]).bit_count()
            if distance <= radius:
                for payload in node["payloads"]:
                    yield distance, payload
            lower, upper = distance - radius, distance + radius
            for edge, child in node["children"].items():
                if lower <= edge <= upper:
                    stack.append(child)


def split_pair_name(left: str, right: str) -> str:
    order = {name: index for index, name in enumerate(VALID_SPLITS)}
    first, second = sorted((left, right), key=order.__getitem__)
    return f"{first}-{second}"


def analyze_cross_split_duplicates(
    records: list[dict], candidate_writer: csv.DictWriter, audit_name: str, radius: int
) -> dict:
    by_md5: dict[str, list[dict]] = defaultdict(list)
    by_split: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_md5[record["md5"]].append(record)
        by_split[record["split"]].append(record)

    exact_groups = []
    exact_pair_counts = Counter()
    for digest, group in by_md5.items():
        splits = {item["split"] for item in group}
        if len(splits) < 2:
            continue
        pair_count = 0
        for left_index, left in enumerate(group):
            for right in group[left_index + 1 :]:
                if left["split"] != right["split"]:
                    exact_pair_counts[split_pair_name(left["split"], right["split"])] += 1
                    pair_count += 1
        exact_groups.append(
            {
                "md5": digest,
                "cross_split_pairs": pair_count,
                "files": [
                    {"path": item["path"], "split": item["split"]} for item in group
                ],
            }
        )

    near_counts = Counter()
    perceptual_counts = Counter()
    distance_counts = Counter()
    examples = []
    for split_a, split_b in (("train", "val"), ("train", "test"), ("val", "test")):
        left, right = by_split[split_a], by_split[split_b]
        tree_records, query_records = (left, right) if len(left) <= len(right) else (right, left)
        tree = BKTree()
        for record in tree_records:
            tree.add(record["phash_int"], record)
        pair_name = split_pair_name(split_a, split_b)
        for query_record in query_records:
            for distance, match_record in tree.query(query_record["phash_int"], radius):
                perceptual_counts[pair_name] += 1
                distance_counts[str(distance)] += 1
                is_exact = query_record["md5"] == match_record["md5"]
                if not is_exact:
                    near_counts[pair_name] += 1
                candidate = {
                    "audit": audit_name,
                    "split_pair": pair_name,
                    "hamming_distance": distance,
                    "md5_exact": str(is_exact).lower(),
                    "path_a": match_record["path"],
                    "split_a": match_record["split"],
                    "class_a": match_record.get("class_name", ""),
                    "path_b": query_record["path"],
                    "split_b": query_record["split"],
                    "class_b": query_record.get("class_name", ""),
                    "phash_a": f"{match_record['phash_int']:016x}",
                    "phash_b": f"{query_record['phash_int']:016x}",
                }
                candidate_writer.writerow(candidate)
                if len(examples) < 50:
                    examples.append(candidate)

    return {
        "exact_cross_split_duplicate_groups": len(exact_groups),
        "exact_cross_split_duplicate_pairs": sum(exact_pair_counts.values()),
        "exact_pairs_by_split": dict(sorted(exact_pair_counts.items())),
        "exact_group_details": exact_groups,
        "perceptual_candidates_hamming_le_radius_including_exact": sum(
            perceptual_counts.values()
        ),
        "perceptual_candidates_by_split_including_exact": dict(
            sorted(perceptual_counts.items())
        ),
        "near_duplicate_pairs_excluding_exact_md5": sum(near_counts.values()),
        "near_pairs_by_split_excluding_exact_md5": dict(sorted(near_counts.items())),
        "perceptual_distance_counts": dict(sorted(distance_counts.items())),
        "candidate_examples_first_50": examples,
    }


def extract_dataset_features(
    dataset_root: Path, relative_paths: list[str], workers: int
) -> tuple[dict[str, dict], dict]:
    missing = [path for path in relative_paths if not (dataset_root / path).is_file()]
    existing = [(path, dataset_root / path) for path in relative_paths if path not in set(missing)]
    print(
        f"  Inspecting {len(existing):,} files with {workers} workers "
        f"({len(missing):,} missing)...",
        flush=True,
    )
    features: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, result in enumerate(executor.map(inspect_image, existing), start=1):
            features[result["path"]] = result
            if index % 2000 == 0 or index == len(existing):
                print(f"    processed {index:,}/{len(existing):,}", flush=True)
    return features, {"missing_files": missing}


def summarize_quality(
    rows: list[dict], features: dict[str, dict], nominal_size: tuple[int, int]
) -> tuple[list[dict], dict]:
    valid_records = []
    damaged = []
    missing = []
    dimensions = Counter()
    modes = Counter()
    unexpected_dimensions = []
    non_rgb = []
    split_counts = Counter()

    for row in rows:
        relative_path = row["path"]
        feature = features.get(relative_path)
        if feature is None:
            missing.append(relative_path)
            continue
        if not feature["readable"]:
            damaged.append({"path": relative_path, "error": feature["error"]})
            continue
        size = (feature["width"], feature["height"])
        dimensions[f"{size[0]}x{size[1]}"] += 1
        modes[feature["mode"]] += 1
        if size != nominal_size:
            unexpected_dimensions.append(
                {"path": relative_path, "width": size[0], "height": size[1]}
            )
        if feature["mode"] != "RGB" or feature["bands"] != ["R", "G", "B"]:
            non_rgb.append(
                {"path": relative_path, "mode": feature["mode"], "bands": feature["bands"]}
            )
        record = dict(row)
        record.update(
            {
                "md5": feature["md5"],
                "phash_int": int(feature["phash"], 16),
            }
        )
        valid_records.append(record)
        split_counts[row["split"]] += 1

    summary = {
        "manifest_images": len(rows),
        "valid_images": len(valid_records),
        "missing_files": len(missing),
        "missing_file_paths": missing,
        "damaged_files": len(damaged),
        "damaged_file_details": damaged,
        "split_counts": dict(sorted(split_counts.items())),
        "dimension_counts": dict(sorted(dimensions.items())),
        "unexpected_dimension_files": len(unexpected_dimensions),
        "unexpected_dimension_details": unexpected_dimensions,
        "mode_counts": dict(sorted(modes.items())),
        "non_rgb_files": len(non_rgb),
        "non_rgb_details": non_rgb,
    }
    return valid_records, summary


def print_audit_summary(report: dict, radius: int) -> None:
    quality = report["quality"]
    duplicate = report["duplicates"]
    print(f"\n[{report['audit']}]", flush=True)
    print(
        f"  valid={quality['valid_images']:,}, damaged={quality['damaged_files']:,}, "
        f"missing={quality['missing_files']:,}, non_RGB={quality['non_rgb_files']:,}",
        flush=True,
    )
    print(
        f"  dimensions={quality['dimension_counts']}; "
        f"unexpected={quality['unexpected_dimension_files']:,}",
        flush=True,
    )
    print(
        "  exact cross-split duplicate groups="
        f"{duplicate['exact_cross_split_duplicate_groups']:,}, pairs="
        f"{duplicate['exact_cross_split_duplicate_pairs']:,} "
        f"{duplicate['exact_pairs_by_split']}",
        flush=True,
    )
    print(
        f"  pHash distance <= {radius} cross-split candidates="
        f"{duplicate['perceptual_candidates_hamming_le_radius_including_exact']:,} "
        "(including MD5-exact); near pairs excluding MD5-exact="
        f"{duplicate['near_duplicate_pairs_excluding_exact_md5']:,} "
        f"{duplicate['near_pairs_by_split_excluding_exact_md5']}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit",
        action="append",
        choices=[spec.name for spec in DEFAULT_SPECS],
        help="Audit only the selected configuration; repeat for multiple audits.",
    )
    parser.add_argument("--phash-radius", type=int, default=2)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.phash_radius < 0 or args.phash_radius > 8:
        raise ValueError("--phash-radius must be between 0 and 8")
    selected = [spec for spec in DEFAULT_SPECS if not args.audit or spec.name in args.audit]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifests = {}
    for spec in selected:
        rows, diagnostics = read_manifest(spec.manifest)
        manifests[spec.name] = (spec, rows, diagnostics)

    # Reuse image decoding and hashes for manifests that share a dataset root.
    feature_sets: dict[Path, dict[str, dict]] = {}
    for dataset_root in dict.fromkeys(spec.dataset_root for spec in selected):
        relative_paths = sorted(
            {
                row["path"]
                for spec, rows, _ in manifests.values()
                if spec.dataset_root == dataset_root
                for row in rows
            }
        )
        print(f"\nDataset root: {dataset_root}", flush=True)
        features, _ = extract_dataset_features(dataset_root, relative_paths, args.workers)
        feature_sets[dataset_root] = features

    candidate_path = args.output_dir / "cross_split_phash_candidates.csv"
    report_path = args.output_dir / "dataset_integrity_report.json"
    candidate_fields = [
        "audit",
        "split_pair",
        "hamming_distance",
        "md5_exact",
        "path_a",
        "split_a",
        "class_a",
        "path_b",
        "split_b",
        "class_b",
        "phash_a",
        "phash_b",
    ]
    reports = []
    with candidate_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=candidate_fields)
        writer.writeheader()
        for spec, rows, diagnostics in manifests.values():
            valid_records, quality = summarize_quality(
                rows, feature_sets[spec.dataset_root], spec.nominal_size
            )
            duplicates = analyze_cross_split_duplicates(
                valid_records, writer, spec.name, args.phash_radius
            )
            report = {
                "audit": spec.name,
                "dataset_root": str(spec.dataset_root),
                "manifest": str(spec.manifest),
                "nominal_size": list(spec.nominal_size),
                "manifest_diagnostics": diagnostics,
                "quality": quality,
                "duplicates": duplicates,
            }
            reports.append(report)
            print_audit_summary(report, args.phash_radius)

    overall = {
        "method": {
            "readability": "PIL Image.verify followed by reopen and Image.load",
            "exact_duplicate": "MD5 of source file bytes",
            "near_duplicate": "64-bit pHash; 32x32 grayscale DCT, top-left 8x8; cross-split Hamming distance threshold",
            "phash_radius": args.phash_radius,
            "near_pair_definition": "pHash candidate excluding pairs with identical MD5",
        },
        "audits": reports,
    }
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(overall, handle, indent=2, ensure_ascii=True)
        handle.write("\n")

    print(f"\nJSON report: {report_path}", flush=True)
    print(f"Candidate CSV: {candidate_path}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
