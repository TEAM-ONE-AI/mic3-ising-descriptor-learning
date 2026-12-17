"""Portable layout and temporary adapter for unchanged historical research scripts."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]

def stage_legacy(destination):
    """Restore historical relative paths in a disposable directory, verifying inputs."""
    destination = Path(destination)
    entries = json.loads((ROOT / "data/manifest.json").read_text())["files"]
    for entry in entries:
        source = ROOT / entry["path"]
        if hashlib.sha256(source.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Hash mismatch: {source}")
        target = destination / entry.get("original_path", entry["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return destination
