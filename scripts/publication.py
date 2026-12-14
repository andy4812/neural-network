"""Publish verified outputs without moving temporary-directory permissions with them."""

from pathlib import Path
import shutil
import tempfile


def publish(pairs):
    """Finish all copies before replacing any file. Each replacement is atomic."""
    pending = []
    try:
        for source, destination in pairs:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and source.read_bytes() == destination.read_bytes():
                continue
            with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as f:
                pending.append((Path(f.name), destination))
                with source.open("rb") as original:
                    shutil.copyfileobj(original, f)
        for temporary, destination in pending:
            temporary.replace(destination)
    finally:
        for temporary, _ in pending:
            temporary.unlink(missing_ok=True)
