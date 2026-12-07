import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

MANIFEST_CACHE = {}
PATHS_CACHE = {}


def collection_dir(name, snapshot_dir=None):
    if snapshot_dir is None:
        snapshot_dir = config.SNAPSHOT_DIR
    return Path(snapshot_dir) / name


def list_collections(snapshot_dir=None):
    if snapshot_dir is None:
        snapshot_dir = config.SNAPSHOT_DIR
    snapshot_dir = Path(snapshot_dir)
    if not snapshot_dir.exists():
        return []
    names = []
    for child in sorted(snapshot_dir.iterdir()):
        if (child / "manifest.json").exists():
            names.append(child.name)
    return names


def load_manifest(name, snapshot_dir=None):
    key = str(collection_dir(name, snapshot_dir))
    if key not in MANIFEST_CACHE:
        manifest_path = Path(key) / "manifest.json"
        MANIFEST_CACHE[key] = json.loads(manifest_path.read_text())
    return MANIFEST_CACHE[key]


def load_paths(name, snapshot_dir=None):
    key = str(collection_dir(name, snapshot_dir))
    if key not in PATHS_CACHE:
        files_table = pd.read_parquet(Path(key) / "files.parquet", columns=["file_id", "path"])
        path_list = [""] * len(files_table)
        file_id_by_path = {}
        for file_id, path in zip(files_table["file_id"].tolist(), files_table["path"].tolist()):
            path_list[file_id] = path
            file_id_by_path[path] = file_id
        PATHS_CACHE[key] = (path_list, file_id_by_path)
    return PATHS_CACHE[key]
