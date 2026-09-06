#!/usr/bin/env python3
"""Summarize the strict SG-Gate/deformable 2x2 experiment over three seeds."""

import argparse
import json
from pathlib import Path
import statistics


CELLS = ("no-no", "sg-only", "deform-only", "full")
SEEDS = (42, 123, 2024)


def sample_stats(values):
    return {
        "values": values,
        "mean": statistics.mean(values),
        "sample_std": statistics.stdev(values),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root", type=Path,
        default=Path(__file__).resolve().parents[2] / "runs",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parents[2] / "results" / "sgv2-factorial-summary.json",
    )
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    records = {}
    missing = []
    for cell in CELLS:
        records[cell] = {}
        for seed in SEEDS:
            run = args.runs_root / f"nwpu_resisc45-ad_tesnet-full-sgv2-{cell}-seed{seed}"
            metrics_path = run / "test_metrics.json"
            if not metrics_path.exists():
                missing.append(str(metrics_path))
                continue
            metrics = json.loads(metrics_path.read_text())
            records[cell][seed] = {
                "accuracy": 100.0 * metrics["accuracy"],
                "macro_f1": 100.0 * metrics["macro_f1"],
                "run": str(run),
            }
    if missing and not args.allow_partial:
        raise SystemExit("Missing completed runs:\n" + "\n".join(missing))

    summary = {"seeds": list(SEEDS), "cells": {}, "missing": missing}
    for cell in CELLS:
        available = records[cell]
        if len(available) == len(SEEDS):
            summary["cells"][cell] = {
                metric: sample_stats([available[seed][metric] for seed in SEEDS])
                for metric in ("accuracy", "macro_f1")
            }
        else:
            summary["cells"][cell] = {"available": available}

    if not missing:
        summary["factorial_interaction"] = {
            metric: sample_stats([
                records["full"][seed][metric]
                - records["deform-only"][seed][metric]
                - records["sg-only"][seed][metric]
                + records["no-no"][seed][metric]
                for seed in SEEDS
            ])
            for metric in ("accuracy", "macro_f1")
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
