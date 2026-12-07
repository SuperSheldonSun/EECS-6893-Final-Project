import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from search import catalog


def search_reference(collection_name, query, k, snapshot_dir=None):
    folder = catalog.collection_dir(collection_name, snapshot_dir)
    path_list, _ = catalog.load_paths(collection_name, snapshot_dir)
    lines_table = pd.read_parquet(folder / "lines.parquet")

    total_matches = 0
    results = []
    for file_id, line_no, text in zip(lines_table["file_id"].tolist(), lines_table["line_no"].tolist(), lines_table["text"].tolist()):
        if query in text:
            total_matches += 1
            if len(results) < k:
                results.append({"file_id": file_id, "path": path_list[file_id], "line_no": line_no, "text": text})

    return {"total_matches": total_matches, "results": results}
