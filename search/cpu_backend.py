import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from search import catalog

RG_COMMON_FLAGS = ["--fixed-strings", "--case-sensitive", "--no-config", "--no-ignore",
                   "--hidden", "--color", "never", "--null"]


def run_ripgrep(extra_args, files_dir):
    command = [config.RG_BINARY] + RG_COMMON_FLAGS + extra_args
    process = subprocess.run(command, cwd=files_dir, capture_output=True)
    if process.returncode not in (0, 1):
        raise RuntimeError("ripgrep error: " + process.stderr.decode("utf-8", "replace"))
    return [line for line in process.stdout.split(b"\n") if line != b""]


def search_cpu(collection_name, query, k, rg_threads=None, snapshot_dir=None):
    if rg_threads is None:
        rg_threads = config.RG_THREADS
    files_dir = catalog.collection_dir(collection_name, snapshot_dir) / "files"
    path_list, file_id_by_path = catalog.load_paths(collection_name, snapshot_dir)

    search_start = time.perf_counter()
    count_lines = run_ripgrep(["--count", "--threads", str(rg_threads), "-e", query], files_dir)
    search_seconds = time.perf_counter() - search_start

    result_start = time.perf_counter()
    matched_files = []
    total_matches = 0
    for output_line in count_lines:
        path_bytes, count_bytes = output_line.split(b"\x00", 1)
        path = path_bytes.decode("utf-8")
        if path.startswith("./"):
            path = path[2:]
        line_count = int(count_bytes)
        matched_files.append((file_id_by_path[path], path, line_count))
        total_matches += line_count
    matched_files.sort()

    needed_paths = []
    covered = 0
    for file_id, path, line_count in matched_files:
        if covered >= k:
            break
        needed_paths.append(path)
        covered += line_count

    results = []
    if len(needed_paths) > 0 and k > 0:
        fetch_args = ["--line-number", "--no-heading", "--with-filename", "--threads", "1",
                      "--max-count", str(k), "-e", query, "--"] + needed_paths
        for output_line in run_ripgrep(fetch_args, files_dir):
            path_bytes, rest = output_line.split(b"\x00", 1)
            line_number_bytes, text_bytes = rest.split(b":", 1)
            path = path_bytes.decode("utf-8")
            results.append({
                "file_id": file_id_by_path[path],
                "path": path,
                "line_no": int(line_number_bytes),
                "text": text_bytes.decode("utf-8"),
            })
        results.sort(key=lambda item: (item["file_id"], item["line_no"]))
        results = results[:k]
    result_seconds = time.perf_counter() - result_start

    return {
        "total_matches": total_matches,
        "results": results,
        "evicted": [],
        "timings": {"evict_s": 0.0, "load_s": 0.0, "search_s": search_seconds, "result_s": result_seconds},
    }
