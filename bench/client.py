import argparse
import asyncio
import csv
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

CSV_COLUMNS = ["run_name", "workload", "mode", "request_id", "collection", "query_type", "query_len", "arrival_s",
               "sent_at_s", "end_to_end_s", "status", "backend", "reason", "total_matches", "predicted_total_s",
               "queue_wait_s", "evict_s", "load_s", "search_s", "result_s", "overhead_s", "service_total_s", "evicted",
               "pred_wait_s", "pred_switch_s", "pred_exec_s", "pred_raw_exec_s", "calib_cpu_exec_s", "calib_gpu_exec_s", "calib_gpu_load_s",
               "pred_penalty_s", "pred_future_requests", "pred_score_s",
               "gpu_mode", "error"]

TIMING_KEYS = ["queue_wait_s", "evict_s", "load_s", "search_s", "result_s", "overhead_s", "service_total_s"]
PREDICTED_KEYS = {"pred_wait_s": "wait_s", "pred_switch_s": "switch_s", "pred_exec_s": "exec_s",
                  "pred_raw_exec_s": "raw_exec_s", "pred_penalty_s": "penalty_s",
                  "pred_future_requests": "future_requests", "pred_score_s": "score_s"}


def percentile(sorted_values, fraction):
    return sorted_values[int(fraction * (len(sorted_values) - 1))]


def fill_row_from_response(row, body):
    row["backend"] = body["backend"]
    row["reason"] = body["reason"]
    row["total_matches"] = body["total_matches"]
    row["predicted_total_s"] = body["predicted_total_s"]
    row["gpu_mode"] = body["gpu_mode"]
    for key in TIMING_KEYS:
        row[key] = body["timings"][key]
    row["evicted"] = "|".join(body["evicted"])
    for column, key in PREDICTED_KEYS.items():
        row[column] = body["predicted"].get(key)
    row["calib_cpu_exec_s"] = body["calib"]["cpu_exec"]
    row["calib_gpu_exec_s"] = body["calib"]["gpu_exec"]
    row["calib_gpu_load_s"] = body["calib"]["gpu_load"]


async def replay(workload_name, mode, run_name, speed, url, output_path):
    requests = [json.loads(line) for line in open(config.WORKLOAD_DIR / f"{workload_name}.jsonl")]
    rows = []
    limits = httpx.Limits(max_connections=500, max_keepalive_connections=100, keepalive_expiry=2.0)
    async with httpx.AsyncClient(base_url=url, timeout=300.0, limits=limits) as client:
        start_time = time.perf_counter()

        async def send_one(request):
            target_time = start_time + request["arrival_s"] / speed
            delay = target_time - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)

            sent_at = time.perf_counter()
            row = {"run_name": run_name, "workload": workload_name, "mode": mode, "request_id": request["request_id"],
                   "collection": request["collection"], "query_type": request["query_type"], "query_len": request["query_len"],
                   "arrival_s": request["arrival_s"], "sent_at_s": sent_at - start_time, "error": ""}
            payload = {"collection": request["collection"], "query": request["query"],
                       "k": request["k"], "mode": mode, "request_tag": run_name}
            try:
                response = await client.post("/search", json=payload)
                row["end_to_end_s"] = time.perf_counter() - sent_at
                row["status"] = response.status_code
                if response.status_code == 200:
                    fill_row_from_response(row, response.json())
                else:
                    row["error"] = response.text[:200]
            except Exception as error:
                row["end_to_end_s"] = time.perf_counter() - sent_at
                row["status"] = -1
                row["error"] = repr(error)[:200]
            rows.append(row)

        await asyncio.gather(*[send_one(request) for request in requests])

    rows.sort(key=lambda row: row["request_id"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", required=True)
    parser.add_argument("--mode", default="auto", choices=["cpu", "gpu_reload", "gpu", "size", "auto"])
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--speed", type=float, default=1.0, help="> 1 replays faster (shorter gaps between arrivals)")
    parser.add_argument("--url", default=config.SERVICE_URL)
    args = parser.parse_args()

    run_name = args.run_name or f"{args.workload}__{args.mode}"
    output_path = config.EVAL_DIR / "runs" / f"{run_name}.csv"
    rows = asyncio.run(replay(args.workload, args.mode, run_name, args.speed, args.url, output_path))

    ok_latencies = sorted(row["end_to_end_s"] for row in rows if row["status"] == 200)
    error_count = len(rows) - len(ok_latencies)
    if len(ok_latencies) > 0:
        p50 = percentile(ok_latencies, 0.50)
        p95 = percentile(ok_latencies, 0.95)
        print(f"[client] {run_name}: {len(ok_latencies)} ok, {error_count} errors, P50 {p50 * 1000:.1f} ms, P95 {p95 * 1000:.1f} ms → {output_path}")
    else:
        print(f"[client] {run_name}: all requests failed, {error_count} errors")
