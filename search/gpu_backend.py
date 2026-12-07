import gc
import json
import sys
import time
from pathlib import Path

import numpy
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from search import catalog

try:
    import cudf
    import cupy
    GPU_MODE = "cudf"
except Exception:
    cudf = None
    cupy = None
    if config.ALLOW_SIMULATED_GPU:
        GPU_MODE = "simulated"
    else:
        GPU_MODE = "unavailable"

CACHE = {}
USE_COUNTER = [0]
BUDGET = {"bytes": None, "total_bytes": None}
MEASURED_GPU_BYTES = {}


def gpu_available():
    return GPU_MODE in ("cudf", "simulated")


def synchronize():
    if GPU_MODE == "cudf":
        cupy.cuda.Device().synchronize()


def gpu_memory_info():
    if GPU_MODE == "cudf":
        free_bytes, total_bytes = cupy.cuda.runtime.memGetInfo()
        return int(free_bytes), int(total_bytes)
    total_bytes = config.SIMULATED_GPU_MEMORY_BYTES
    return total_bytes - cache_used_bytes(), total_bytes


def collection_gpu_bytes(collection_name, snapshot_dir=None):
    if len(MEASURED_GPU_BYTES) == 0 and config.PROFILE_MEMORY_JSON.exists():
        memory_summary = json.loads(config.PROFILE_MEMORY_JSON.read_text())
        for name, entry in memory_summary.get("collections", {}).items():
            MEASURED_GPU_BYTES[name] = int(entry.get("gpu_resident_bytes", 0))
    if snapshot_dir is None and MEASURED_GPU_BYTES.get(collection_name, 0) > 0:
        return MEASURED_GPU_BYTES[collection_name]
    text_bytes = catalog.load_manifest(collection_name, snapshot_dir)["text_bytes"]
    return int(text_bytes * config.GPU_MEMORY_FACTOR)


def reload_measured_sizes():
    MEASURED_GPU_BYTES.clear()


def set_budget_mb(budget_mb):
    if budget_mb is None or budget_mb <= 0:
        BUDGET["bytes"] = None
    else:
        BUDGET["bytes"] = int(budget_mb * 1024 * 1024)


def budget_bytes():
    if BUDGET["total_bytes"] is None:
        if GPU_MODE == "cudf":
            free_bytes, total_bytes = cupy.cuda.runtime.memGetInfo()
            BUDGET["total_bytes"] = int(total_bytes)
        else:
            BUDGET["total_bytes"] = config.SIMULATED_GPU_MEMORY_BYTES
    max_bytes = int(BUDGET["total_bytes"] * 0.9)

    if BUDGET["bytes"] is not None:
        return min(BUDGET["bytes"], max_bytes)
    if config.GPU_VRAM_BUDGET_MB > 0:
        return min(config.GPU_VRAM_BUDGET_MB * 1024 * 1024, max_bytes)
    return max_bytes


def cache_used_bytes():
    return sum(entry["gpu_bytes"] for entry in CACHE.values())


def release_device_memory():
    if config.GPU_GC_ON_EVICT:
        gc.collect()
    if GPU_MODE == "cudf":
        cupy.get_default_memory_pool().free_all_blocks()


def read_lines_to_device(collection_name, snapshot_dir=None):
    parquet_path = catalog.collection_dir(collection_name, snapshot_dir) / "lines.parquet"
    load_start = time.perf_counter()
    if GPU_MODE == "cudf":
        lines_df = cudf.read_parquet(str(parquet_path))
    else:
        lines_df = pd.read_parquet(parquet_path)
    synchronize()
    return lines_df, time.perf_counter() - load_start


def least_recently_used(cache):
    return min(cache, key=lambda name: cache[name]["last_used"])


def load_collection(collection_name, snapshot_dir=None):
    USE_COUNTER[0] += 1
    if collection_name in CACHE:
        CACHE[collection_name]["last_used"] = USE_COUNTER[0]
        return 0.0, 0.0, []

    needed_bytes = collection_gpu_bytes(collection_name, snapshot_dir)
    limit_bytes = budget_bytes()
    if needed_bytes > limit_bytes:
        raise MemoryError(f"collection {collection_name} needs ~{needed_bytes / 2**20:.0f} MiB, "
                          f"VRAM budget is {limit_bytes / 2**20:.0f} MiB")

    evict_start = time.perf_counter()
    evicted_names = []
    while len(CACHE) > 0 and cache_used_bytes() + needed_bytes > limit_bytes:
        victim_name = least_recently_used(CACHE)
        del CACHE[victim_name]
        evicted_names.append(victim_name)
    evict_seconds = 0.0
    if len(evicted_names) > 0:
        release_device_memory()
        synchronize()
        evict_seconds = time.perf_counter() - evict_start

    free_before, _ = gpu_memory_info()
    lines_df, load_seconds = read_lines_to_device(collection_name, snapshot_dir)
    free_after, _ = gpu_memory_info()
    if GPU_MODE == "cudf":
        measured_bytes = max(0, free_before - free_after)
    else:
        measured_bytes = needed_bytes
    CACHE[collection_name] = {
        "lines": lines_df,
        "gpu_bytes": needed_bytes,
        "measured_bytes": measured_bytes,
        "last_used": USE_COUNTER[0],
    }
    return evict_seconds, load_seconds, evicted_names


def unload_collection():
    CACHE.clear()
    release_device_memory()


def search_lines(lines_df, path_list, query, k):
    search_start = time.perf_counter()
    match_mask = lines_df["text"].str.contains(query, regex=False)
    total_matches = int(match_mask.sum())
    synchronize()
    search_seconds = time.perf_counter() - search_start

    result_start = time.perf_counter()
    results = []
    if total_matches > 0 and k > 0:
        if GPU_MODE == "cudf":
            first_positions = cupy.asnumpy(cupy.flatnonzero(match_mask.values)[:k]).tolist()
            top_rows = lines_df.iloc[first_positions].to_pandas()
        else:
            first_positions = numpy.flatnonzero(match_mask.to_numpy())[:k].tolist()
            top_rows = lines_df.iloc[first_positions]
        for file_id, line_no, text in zip(top_rows["file_id"].tolist(), top_rows["line_no"].tolist(), top_rows["text"].tolist()):
            results.append({"file_id": int(file_id), "path": path_list[int(file_id)], "line_no": int(line_no), "text": text})
    result_seconds = time.perf_counter() - result_start
    return total_matches, results, search_seconds, result_seconds


def search_gpu(collection_name, query, k, reload=False, snapshot_dir=None):
    if not gpu_available():
        raise RuntimeError("GPU not available")
    path_list, _ = catalog.load_paths(collection_name, snapshot_dir)

    if reload:
        evict_seconds = 0.0
        evicted_names = []
        lines_df, load_seconds = read_lines_to_device(collection_name, snapshot_dir)
        total_matches, results, search_seconds, result_seconds = search_lines(lines_df, path_list, query, k)
        del lines_df
        release_device_memory()
    else:
        evict_seconds, load_seconds, evicted_names = load_collection(collection_name, snapshot_dir)
        lines_df = CACHE[collection_name]["lines"]
        total_matches, results, search_seconds, result_seconds = search_lines(lines_df, path_list, query, k)

    return {
        "total_matches": total_matches,
        "results": results,
        "evicted": evicted_names,
        "timings": {"evict_s": evict_seconds, "load_s": load_seconds, "search_s": search_seconds, "result_s": result_seconds},
    }
