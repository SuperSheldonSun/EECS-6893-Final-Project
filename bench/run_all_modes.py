import argparse
import asyncio
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from bench.client import percentile, replay
from search import gpu_backend

BUDGET_INDEPENDENT_MODES = ("cpu", "gpu_reload")

parser = argparse.ArgumentParser()
parser.add_argument("--workloads", nargs="+", required=True)
parser.add_argument("--modes", nargs="+", default=["cpu", "gpu_reload", "gpu", "size", "auto"])
parser.add_argument("--preload-states", nargs="+", default=["resident"])
parser.add_argument("--budgets", nargs="+", default=["0"])
parser.add_argument("--online-calib", nargs="+", default=["on"], choices=["on", "off"])
parser.add_argument("--amortize", default="on", choices=["on", "off"],
                    help="off: auto without amortization / eviction penalty, saved as auto-greedy (ablation)")
parser.add_argument("--tag", default="", help="appended to the workload name to tell service configs apart (e.g. cpu1x2)")
parser.add_argument("--speed", type=float, default=1.0)
parser.add_argument("--url", default=config.SERVICE_URL)
args = parser.parse_args()

health = httpx.get(args.url + "/health", timeout=10).json()
print(f"[run] service GPU mode: {health['gpu_mode']}, timing table loaded: {health['timing_table_loaded']}, "
      f"CPU {health['cpu_workers']} × {health['rg_threads']}")


def sweep_levels_mib(collection_names):
    sizes = sorted((gpu_backend.collection_gpu_bytes(name) for name in collection_names), reverse=True)
    level_bytes = [sum(sizes[1:]), sizes[0], sum(sizes[:2]), sum(sizes)]
    levels = []
    for value in level_bytes:
        mib = int(math.ceil(value * 1.05 / 2**20))
        if mib > 0 and mib not in levels:
            levels.append(mib)
    levels.sort()
    return levels


def parse_budgets(budget_texts, collection_names):
    budget_list = []
    for budget_text in budget_texts:
        if budget_text.startswith("sweep"):
            levels = sweep_levels_mib(collection_names)
            if budget_text == "sweep":
                budget_list += levels
            else:
                level_number = int(budget_text[len("sweep"):])
                budget_list.append(levels[level_number - 1])
        else:
            budget_list.append(int(budget_text))
    return budget_list


def variant_name(mode, calib_state):
    variant = mode
    if calib_state == "off":
        variant = mode + "-nocalib"
    if args.amortize == "off" and mode == "auto":
        variant = variant.replace("auto", "auto-greedy")
    return variant


for workload_name in args.workloads:
    requests = [json.loads(line) for line in open(config.WORKLOAD_DIR / f"{workload_name}.jsonl")]
    collection_counter = Counter(request["collection"] for request in requests)
    most_used_collection = collection_counter.most_common(1)[0][0]

    budget_list = parse_budgets(args.budgets, list(collection_counter))
    print(f"[run] {workload_name}: budget levels {budget_list} MiB (0 = no limit)")

    workload_label = workload_name
    if args.tag != "":
        workload_label = workload_name + "@" + args.tag

    once_budget = 0 if 0 in budget_list else max(budget_list)

    for preload_state in args.preload_states:
        for mode in args.modes:
            for budget_mib in budget_list:
                budget_independent = mode in BUDGET_INDEPENDENT_MODES and len(budget_list) > 1
                if budget_independent and budget_mib != once_budget:
                    continue
                for calib_state in args.online_calib:
                    if calib_state == "off" and mode != "auto":
                        continue

                    reset_body = {"vram_budget_mb": budget_mib, "online_calib": calib_state == "on",
                                  "amortize": args.amortize == "on"}
                    httpx.post(args.url + "/reset", json=reset_body, timeout=120)
                    if preload_state == "resident" and mode not in BUDGET_INDEPENDENT_MODES:
                        preload_response = httpx.post(args.url + "/preload", json={"collection": most_used_collection}, timeout=300)
                        if preload_response.status_code != 200:
                            print(f"[run] preload failed: {preload_response.text}")

                    if budget_independent:
                        budget_label = "any"
                    elif budget_mib == 0:
                        budget_label = "unl"
                    else:
                        budget_label = str(budget_mib)
                    run_name = f"{workload_label}__{preload_state}__b{budget_label}__{variant_name(mode, calib_state)}"
                    output_path = config.EVAL_DIR / "runs" / f"{run_name}.csv"

                    run_start = time.perf_counter()
                    rows = asyncio.run(replay(workload_name, mode, run_name, args.speed, args.url, output_path))
                    ok_latencies = sorted(row["end_to_end_s"] for row in rows if row["status"] == 200)
                    p50 = percentile(ok_latencies, 0.50) if ok_latencies else float("nan")
                    p95 = percentile(ok_latencies, 0.95) if ok_latencies else float("nan")
                    print(f"[run] {run_name}: {len(ok_latencies)}/{len(rows)} ok, P50 {p50 * 1000:.1f} ms, "
                          f"P95 {p95 * 1000:.1f} ms, took {time.perf_counter() - run_start:.0f}s")
                    time.sleep(1.0)
