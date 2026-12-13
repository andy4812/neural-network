"""Pinned ETTh2 snapshot using the SAME hourly schema/split/scaler as ETTh1."""

import hashlib
import shutil
import subprocess
from pathlib import Path

from .data import DATA_COMMIT, ETTh1Data
from .windows import audit_data


ETTH2_URL = f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/{DATA_COMMIT}/ETT-small/ETTh2.csv"
ETTH2_SHA256 = "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b"


class ETTh2Data(ETTh1Data):
    def __init__(self, path: Path, verify_snapshot: bool = True):
        path = Path(path)
        if verify_snapshot and hashlib.sha256(path.read_bytes()).hexdigest() != ETTH2_SHA256:
            raise ValueError("ETTh2 does not match the pinned official snapshot")
        # Reuse precisely the existing feature order, 60/20/20 boundaries, and
        # training-only population standard deviation. Do not reuse ETTh1 values.
        super().__init__(path)

    def manifest(self):
        result = super().manifest()
        result.update(dataset="ETTh2", source_url=ETTH2_URL, expected_sha256=ETTH2_SHA256)
        return result


def download_etth2(path: Path):
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != ETTH2_SHA256:
            raise ValueError("Existing ETTh2 file has an unexpected hash; it was not overwritten")
        return
    if shutil.which("curl") is None:
        raise RuntimeError(f"Download {ETTH2_URL} manually to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    try:
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--max-time", "60",
                        "--output", str(temporary), ETTH2_URL], check=True)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != ETTH2_SHA256:
            raise ValueError("Downloaded ETTh2 hash does not match the pinned snapshot")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def audit_etth2(data: ETTh2Data, require_pinned_hash: bool = True):
    actual = data.manifest()["sha256"]
    if require_pinned_hash and actual != ETTH2_SHA256:
        raise ValueError("ETTh2 identity check failed")
    # The old audit's hard-coded identity is ETTh1. Reuse its structural/window
    # checks, with ETTh2 identity checked explicitly above, not silently disabled.
    audit = audit_data(data, require_pinned_hash=False)
    audit.update(dataset="ETTh2", source_url=ETTH2_URL, expected_sha256=ETTH2_SHA256,
                 pinned_sha256_match=actual == ETTH2_SHA256,
                 dataset_identity_verified=actual == ETTH2_SHA256)
    return audit
