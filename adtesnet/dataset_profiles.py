"""Dataset locations and label spaces for the paper experiments."""

import os
from dataclasses import dataclass, replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_ROOT = Path(__file__).resolve().parent / "manifests"
DATA_ROOT = Path(os.environ.get("ADTESNET_DATA_ROOT", PROJECT_ROOT / "data"))


@dataclass(frozen=True)
class DatasetProfile:
    name: str
    data_path: Path
    manifest_dir: Path
    num_classes: int
    weighted_sampling: bool = False

    @property
    def manifest_path(self):
        return self.manifest_dir / "manifest.csv"


PROFILES = {
    "rsicb256": DatasetProfile(
        "rsicb256",
        DATA_ROOT / "RSI-CB256",
        MANIFEST_ROOT / "rsi-cb256",
        35,
        True,
    ),
    "nwpu_resisc45": DatasetProfile(
        "nwpu_resisc45",
        DATA_ROOT / "NWPU-RESISC45",
        MANIFEST_ROOT / "nwpu-resisc45" / "20pct-seed42",
        45,
        False,
    ),
}


def get_profile(name, split_seed=None):
    profile = PROFILES[name]
    if name == "nwpu_resisc45" and split_seed is not None:
        profile = replace(
            profile,
            manifest_dir=(
                MANIFEST_ROOT / "nwpu-resisc45" / f"20pct-seed{split_seed}"
            ),
        )
    return profile
