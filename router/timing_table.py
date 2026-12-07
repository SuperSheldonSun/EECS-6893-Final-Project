import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

QUERY_LENGTH_EDGES = [1, 4, 8, 16, 32]


def query_length_bucket(query_length):
    bucket_label = str(QUERY_LENGTH_EDGES[0])
    for edge in QUERY_LENGTH_EDGES:
        if query_length >= edge:
            bucket_label = str(edge)
    return bucket_label


def scale_by_bytes(points, collection_bytes):
    points = sorted(points)
    smallest_bytes, smallest_seconds = points[0]
    largest_bytes, largest_seconds = points[-1]

    if len(points) == 1:
        return smallest_seconds * collection_bytes / smallest_bytes
    if collection_bytes <= smallest_bytes:
        return smallest_seconds * collection_bytes / smallest_bytes
    if collection_bytes >= largest_bytes:
        return largest_seconds * collection_bytes / largest_bytes

    for index in range(len(points) - 1):
        left_bytes, left_seconds = points[index]
        right_bytes, right_seconds = points[index + 1]
        if left_bytes <= collection_bytes <= right_bytes:
            fraction = (collection_bytes - left_bytes) / (right_bytes - left_bytes)
            return left_seconds + fraction * (right_seconds - left_seconds)
    return largest_seconds


def load_table(path=None):
    if path is None:
        path = config.TIMING_TABLE_JSON
    return json.loads(Path(path).read_text())


def predict_exec(table, backend, collection_bytes, query_length):
    bucket_label = query_length_bucket(query_length)
    points = []
    for entry in table["exec"]:
        if entry["backend"] == backend and entry["qlen_bucket"] == bucket_label:
            points.append((entry["collection_bytes"], entry["median_s"]))
    if len(points) == 0:
        for entry in table["exec_all_lengths"]:
            if entry["backend"] == backend:
                points.append((entry["collection_bytes"], entry["median_s"]))
    return scale_by_bytes(points, collection_bytes)


def predict_load(table, collection_bytes):
    points = [(entry["collection_bytes"], entry["median_s"]) for entry in table["gpu_load"]]
    return scale_by_bytes(points, collection_bytes)


def predict_unload(table, collection_bytes):
    points = [(entry["collection_bytes"], entry["median_s"]) for entry in table.get("gpu_unload", [])]
    if len(points) == 0:
        return 0.0
    return scale_by_bytes(points, collection_bytes)


def build_table():
    import pandas as pd

    profile = pd.read_csv(config.PROFILE_CSV)
    profile["exec_s"] = profile["search_s"] + profile["result_s"]
    profile["qlen_bucket"] = [query_length_bucket(length) for length in profile["query_len"]]

    cpu_rows = profile[(profile["backend"] == "cpu") & (profile["cache_state"] == "warm")]
    gpu_rows = profile[(profile["backend"] == "gpu") & (profile["cache_state"] == "resident")]
    exec_rows = pd.concat([cpu_rows, gpu_rows])

    exec_entries = []
    for (backend, collection, collection_bytes, bucket_label), group in exec_rows.groupby(["backend", "collection", "collection_bytes", "qlen_bucket"]):
        exec_entries.append({"backend": backend, "collection": collection, "collection_bytes": int(collection_bytes),
                             "qlen_bucket": bucket_label, "median_s": float(group["exec_s"].median()),
                             "p95_s": float(group["exec_s"].quantile(0.95)), "samples": int(len(group))})

    exec_all_entries = []
    for (backend, collection, collection_bytes), group in exec_rows.groupby(["backend", "collection", "collection_bytes"]):
        exec_all_entries.append({"backend": backend, "collection": collection, "collection_bytes": int(collection_bytes),
                                 "median_s": float(group["exec_s"].median()), "samples": int(len(group))})

    load_entries = []
    reload_rows = profile[(profile["backend"] == "gpu") & (profile["cache_state"] == "reload")]
    for (collection, collection_bytes), group in reload_rows.groupby(["collection", "collection_bytes"]):
        load_entries.append({"collection": collection, "collection_bytes": int(collection_bytes),
                             "median_s": float(group["load_s"].median()), "samples": int(len(group))})

    unload_entries = []
    gpu_bytes_entries = []
    if config.PROFILE_MEMORY_JSON.exists():
        memory_summary = json.loads(config.PROFILE_MEMORY_JSON.read_text())
        for collection, entry in memory_summary.get("collections", {}).items():
            text_bytes = int(entry["text_bytes"])
            gpu_bytes_entries.append({"collection": collection, "collection_bytes": text_bytes, "gpu_bytes": int(entry["gpu_resident_bytes"])})
            if "unload_s" in entry:
                unload_entries.append({"collection": collection, "collection_bytes": text_bytes, "median_s": float(entry["unload_s"]), "samples": 1})

    medians_by_size = {}
    for entry in exec_all_entries:
        medians_by_size.setdefault(entry["collection_bytes"], {})[entry["backend"]] = entry["median_s"]
    size_threshold_bytes = None
    for collection_bytes in sorted(medians_by_size):
        medians = medians_by_size[collection_bytes]
        if "gpu" in medians and "cpu" in medians and medians["gpu"] < medians["cpu"]:
            size_threshold_bytes = collection_bytes
            break

    table = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu_mode": str(profile["gpu_mode"].iloc[0]),
        "query_length_edges": QUERY_LENGTH_EDGES,
        "exec": exec_entries,
        "exec_all_lengths": exec_all_entries,
        "gpu_load": load_entries,
        "gpu_unload": unload_entries,
        "gpu_bytes": gpu_bytes_entries,
        "size_threshold_bytes": size_threshold_bytes,
    }
    config.TIMING_TABLE_JSON.write_text(json.dumps(table, indent=2))

    print(f"[table] wrote {config.TIMING_TABLE_JSON}: {len(exec_entries)} exec entries, "
          f"{len(load_entries)} load entries, size-routing threshold = {size_threshold_bytes}")
    for entry in exec_all_entries:
        print(f"  {entry['backend']:4s} {entry['collection']:6s} exec median   {entry['median_s'] * 1000:8.2f} ms")
    for entry in load_entries:
        print(f"  gpu  {entry['collection']:6s} load median   {entry['median_s'] * 1000:8.2f} ms")
    for entry in unload_entries:
        print(f"  gpu  {entry['collection']:6s} evict time    {entry['median_s'] * 1000:8.2f} ms")


if __name__ == "__main__":
    build_table()
