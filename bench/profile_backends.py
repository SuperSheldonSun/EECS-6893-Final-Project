import argparse
import csv
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from search import catalog
from search import gpu_backend
from search.cpu_backend import search_cpu

parser = argparse.ArgumentParser()
parser.add_argument("--workload", default="calib")
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--reload-repeats", type=int, default=1, help="repeats for 'GPU reload every time' (it is slow)")
parser.add_argument("--max-queries", type=int, default=40, help="maximum number of distinct queries per collection")
parser.add_argument("--rg-threads", type=int, default=config.RG_THREADS)
parser.add_argument("--cpu-cold", action="store_true", help="also measure the CPU with a cold page cache (needs sudo, Linux only)")
args = parser.parse_args()

workload_path = config.WORKLOAD_DIR / f"{args.workload}.jsonl"
requests = [json.loads(line) for line in open(workload_path)]

queries_by_collection = {}
for request in requests:
    collection_queries = queries_by_collection.setdefault(request["collection"], {})
    if request["query"] not in collection_queries and len(collection_queries) < args.max_queries:
        collection_queries[request["query"]] = request["query_type"]

simulated_note = " (simulated, timings must not be reported)" if gpu_backend.GPU_MODE == "simulated" else ""
print(f"[profile] GPU mode: {gpu_backend.GPU_MODE}{simulated_note}")
config.PROFILE_CSV.parent.mkdir(parents=True, exist_ok=True)
csv_columns = ["backend", "cache_state", "collection", "collection_bytes", "query", "query_type", "query_len",
               "total_matches", "load_s", "search_s", "result_s", "total_s", "repeat", "gpu_mode", "rg_threads"]
csv_file = open(config.PROFILE_CSV, "w", newline="")
csv_writer = csv.DictWriter(csv_file, fieldnames=csv_columns)
csv_writer.writeheader()


def write_row(backend, cache_state, collection_name, collection_bytes, query, query_type, answer, repeat, rg_threads):
    timings = answer["timings"]
    csv_writer.writerow({
        "backend": backend, "cache_state": cache_state,
        "collection": collection_name, "collection_bytes": collection_bytes,
        "query": query, "query_type": query_type, "query_len": len(query),
        "total_matches": answer["total_matches"],
        "load_s": timings["load_s"], "search_s": timings["search_s"], "result_s": timings["result_s"],
        "total_s": timings["load_s"] + timings["search_s"] + timings["result_s"],
        "repeat": repeat, "gpu_mode": gpu_backend.GPU_MODE, "rg_threads": rg_threads,
    })


memory_summary = {"gpu_mode": gpu_backend.GPU_MODE, "collections": {}}
mismatch_count = 0
k = config.DEFAULT_K

for collection_name, query_types in queries_by_collection.items():
    collection_bytes = catalog.load_manifest(collection_name)["text_bytes"]
    print(f"[profile] collection {collection_name}: {len(query_types)} queries")

    search_cpu(collection_name, "warmup_query_text", k, rg_threads=args.rg_threads)
    cpu_totals = {}
    for query, query_type in query_types.items():
        for repeat in range(args.repeats):
            answer = search_cpu(collection_name, query, k, rg_threads=args.rg_threads)
            write_row("cpu", "warm", collection_name, collection_bytes, query, query_type, answer, repeat, args.rg_threads)
        cpu_totals[query] = answer["total_matches"]

    if args.cpu_cold:
        for query, query_type in list(query_types.items())[:10]:
            drop_result = subprocess.run("sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches", shell=True, capture_output=True)
            if drop_result.returncode != 0:
                print("[profile] cannot drop the page cache (needs passwordless sudo), skipping cold-cache CPU runs")
                break
            answer = search_cpu(collection_name, query, k, rg_threads=args.rg_threads)
            write_row("cpu", "cold", collection_name, collection_bytes, query, query_type, answer, 0, args.rg_threads)

    if not gpu_backend.gpu_available():
        print("[profile] GPU not available, CPU only")
        continue

    gpu_backend.unload_collection()
    for query, query_type in query_types.items():
        for repeat in range(args.reload_repeats):
            answer = gpu_backend.search_gpu(collection_name, query, k, reload=True)
            write_row("gpu", "reload", collection_name, collection_bytes, query, query_type, answer, repeat, "")

    gpu_backend.set_budget_mb(None)
    free_before, total_memory = gpu_backend.gpu_memory_info()
    evict_seconds, load_seconds, evicted_names = gpu_backend.load_collection(collection_name)
    free_after, total_memory = gpu_backend.gpu_memory_info()
    memory_summary["collections"][collection_name] = {
        "text_bytes": collection_bytes,
        "gpu_resident_bytes": gpu_backend.CACHE[collection_name]["measured_bytes"],
        "gpu_total_bytes": total_memory,
        "load_s": load_seconds,
    }
    gpu_backend.search_gpu(collection_name, "warmup_query_text", k)
    for query, query_type in query_types.items():
        for repeat in range(args.repeats):
            answer = gpu_backend.search_gpu(collection_name, query, k)
            write_row("gpu", "resident", collection_name, collection_bytes, query, query_type, answer, repeat, "")
        if answer["total_matches"] != cpu_totals[query]:
            mismatch_count += 1
            print(f"[mismatch] {collection_name} {query!r}: cpu={cpu_totals[query]} gpu={answer['total_matches']}")

    unload_start = time.perf_counter()
    gpu_backend.unload_collection()
    gpu_backend.synchronize()
    memory_summary["collections"][collection_name]["unload_s"] = time.perf_counter() - unload_start

csv_file.close()

memory_summary["host_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
memory_summary["mismatch_count"] = mismatch_count
memory_summary["created_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
(config.PROFILE_CSV.parent / "profile_memory.json").write_text(json.dumps(memory_summary, indent=2))
print(f"[profile] wrote {config.PROFILE_CSV}; queries where CPU and GPU totals differ: {mismatch_count}")
