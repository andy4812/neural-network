"""Small, explicit artifact helpers for a reproducible experiment directory."""

import csv
import hashlib
import json
from pathlib import Path


def write_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot infer headers for empty table {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def training_source_hashes(root: Path) -> dict:
    # Evaluation/plotting can be revised independently; their hashes are recorded
    # at test-evaluation time. These files determine data, models and fitting.
    names = ["forecasting/models.py", "forecasting/losses.py", "forecasting/data.py",
             "forecasting/windows.py", "forecasting/training.py", "forecasting/export.py",
             "forecasting/distributions.py", "forecasting/metrics.py",
             "forecasting/engine.py", "forecasting/artifacts.py", "run_smoke.py"]
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}
