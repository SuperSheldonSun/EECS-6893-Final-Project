import asyncio
import json
import resource
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from router import router
from search import catalog
from search import gpu_backend
from search.cpu_backend import search_cpu

app = FastAPI(title="CPU/GPU Agent Text Search")
CPU_POOL = ThreadPoolExecutor(max_workers=config.CPU_WORKERS, thread_name_prefix="cpu")
GPU_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")
LOG_LOCK = threading.Lock()
config.DECISION_LOG.parent.mkdir(parents=True, exist_ok=True)


class SearchRequest(BaseModel):
    collection: str
    query: str
    k: int = config.DEFAULT_K
    mode: str = "auto"
    request_tag: str = ""


class CollectionRequest(BaseModel):
    collection: str


class ResetRequest(BaseModel):
    vram_budget_mb: Optional[int] = None
    online_calib: Optional[bool] = None
    amortize: Optional[bool] = None


ERROR_LOG = config.DECISION_LOG.parent / "errors.log"


@app.middleware("http")
async def log_unhandled_errors(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception:
        with LOG_LOCK:
            with open(ERROR_LOG, "a") as error_file:
                error_file.write(time.strftime("%Y-%m-%d %H:%M:%S") + f" {request.method} {request.url.path}\n" + traceback.format_exc() + "\n")
        raise


@app.get("/health")
def health():
    return {
        "status": "ok",
        "gpu_mode": gpu_backend.GPU_MODE,
        "collections": catalog.list_collections(),
        "timing_table_loaded": router.STATE["table"] is not None,
        "cpu_workers": config.CPU_WORKERS,
        "rg_threads": config.RG_THREADS,
        "modes": router.MODES,
        "gpu_vram_budget_bytes": gpu_backend.budget_bytes() if gpu_backend.gpu_available() else 0,
        "online_calib": router.STATE["online_calib"],
        "amortize": router.STATE["amortize"],
    }


@app.get("/collections")
def collections():
    manifests = []
    for name in catalog.list_collections():
        manifests.append(catalog.load_manifest(name))
    return manifests


@app.get("/state")
def state():
    free_bytes, total_bytes = gpu_backend.gpu_memory_info()
    cache_entries = []
    for name, entry in sorted(gpu_backend.CACHE.items(), key=lambda pair: pair[1]["last_used"]):
        cache_entries.append({"collection": name, "gpu_bytes": entry["gpu_bytes"], "measured_bytes": entry["measured_bytes"], "last_used": entry["last_used"]})
    return {
        "queues": router.queue_snapshot(),
        "gpu_cache": cache_entries,
        "gpu_cache_used_bytes": gpu_backend.cache_used_bytes(),
        "gpu_vram_budget_bytes": gpu_backend.budget_bytes(),
        "gpu_free_bytes": free_bytes,
        "gpu_total_bytes": total_bytes,
        "host_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }


@app.post("/preload")
async def preload(body: CollectionRequest):
    if body.collection not in catalog.list_collections():
        raise HTTPException(404, f"unknown collection {body.collection}")
    fits, fit_reason = router.gpu_can_hold(body.collection)
    if not fits:
        raise HTTPException(400, fit_reason)
    evict_seconds, load_seconds, evicted_names = await asyncio.get_running_loop().run_in_executor(GPU_POOL, gpu_backend.load_collection, body.collection)
    with router.LOCK:
        router.sync_plan_from_cache()
    return {"collection": body.collection, "evict_s": evict_seconds, "load_s": load_seconds, "evicted": evicted_names,
            "cached": list(gpu_backend.CACHE.keys())}


@app.post("/reset")
async def reset(body: Optional[ResetRequest] = None):
    await asyncio.get_running_loop().run_in_executor(GPU_POOL, gpu_backend.unload_collection)
    online_calib = None
    amortize = None
    if body is not None:
        gpu_backend.set_budget_mb(body.vram_budget_mb)
        online_calib = body.online_calib
        amortize = body.amortize
    with router.LOCK:
        router.reset_state(online_calib, amortize)
    return {"status": "reset", "timing_table_loaded": router.STATE["table"] is not None,
            "vram_budget_bytes": gpu_backend.budget_bytes(), "online_calib": router.STATE["online_calib"],
            "amortize": router.STATE["amortize"]}


@app.post("/search")
async def search(body: SearchRequest):
    received_at = time.perf_counter()
    loop = asyncio.get_running_loop()

    if body.collection not in catalog.list_collections():
        raise HTTPException(404, f"unknown collection {body.collection}")
    if body.query == "" or "\n" in body.query:
        raise HTTPException(400, "query must be non-empty and single-line")
    if body.k < 0 or body.k > config.MAX_K:
        raise HTTPException(400, f"k must be in [0, {config.MAX_K}]")
    if body.mode not in router.MODES:
        raise HTTPException(400, f"mode must be one of {router.MODES}")

    with router.LOCK:
        decision = router.decide(body.mode, body.collection, len(body.query))
        job_id = router.register(decision)

    job_record = {"started_at": None, "fallback_error": None, "worker_started_at": None, "worker_finished_at": None}

    def run_gpu_job():
        router.mark_started(job_id)
        job_record["started_at"] = time.perf_counter()
        job_record["worker_started_at"] = job_record["started_at"]
        try:
            return gpu_backend.search_gpu(body.collection, body.query, body.k, reload=decision["reload"])
        except Exception as error:
            job_record["fallback_error"] = repr(error)
            return None
        finally:
            job_record["worker_finished_at"] = time.perf_counter()
            router.mark_finished(job_id)

    def run_cpu_job(cpu_job_id):
        router.mark_started(cpu_job_id)
        job_record["worker_started_at"] = time.perf_counter()
        if job_record["started_at"] is None:
            job_record["started_at"] = job_record["worker_started_at"]
        try:
            return search_cpu(body.collection, body.query, body.k)
        finally:
            job_record["worker_finished_at"] = time.perf_counter()
            router.mark_finished(cpu_job_id)

    if decision["backend"] == "gpu":
        answer = await loop.run_in_executor(GPU_POOL, run_gpu_job)
        if answer is None:
            with router.LOCK:
                router.sync_plan_from_cache()
                fallback_service_s = 0.0
                if decision["prediction"]["cpu"] is not None:
                    fallback_service_s = decision["prediction"]["cpu"]["exec_s"]
                fallback_job_id = router.register({"backend": "cpu", "collection": body.collection, "predicted_service_s": fallback_service_s, "reload": False})
            answer = await loop.run_in_executor(CPU_POOL, run_cpu_job, fallback_job_id)
    else:
        answer = await loop.run_in_executor(CPU_POOL, run_cpu_job, job_id)
    finished_at = time.perf_counter()

    backend_used = decision["backend"]
    reason = decision["reason"]
    if job_record["fallback_error"] is not None:
        backend_used = "cpu"
        reason = reason + f" | GPU error, CPU fallback: {job_record['fallback_error']}"
    used_prediction = decision["prediction"][decision["backend"]]
    actual_switch_s = answer["timings"]["evict_s"] + answer["timings"]["load_s"]
    backend_seconds = answer["timings"]["search_s"] + answer["timings"]["result_s"]
    worker_seconds = finished_at - job_record["worker_started_at"]
    overhead_s = max(0.0, worker_seconds - actual_switch_s - backend_seconds)
    actual_exec_s = backend_seconds + overhead_s
    if job_record["fallback_error"] is None and used_prediction is not None:
        router.record_observation(decision["backend"], used_prediction["raw_exec_s"], actual_exec_s,
                                  used_prediction["raw_switch_s"], actual_switch_s)

    timings = {
        "queue_wait_s": job_record["started_at"] - received_at,
        "evict_s": answer["timings"]["evict_s"],
        "load_s": answer["timings"]["load_s"],
        "search_s": answer["timings"]["search_s"],
        "result_s": answer["timings"]["result_s"],
        "overhead_s": overhead_s,
        "service_total_s": finished_at - received_at,
    }
    predicted = {"wait_s": None, "switch_s": None, "exec_s": None}
    if used_prediction is not None:
        predicted = {"wait_s": used_prediction["wait_s"], "switch_s": used_prediction["evict_s"] + used_prediction["load_s"],
                     "exec_s": used_prediction["exec_s"], "raw_exec_s": used_prediction["raw_exec_s"],
                     "penalty_s": used_prediction["penalty_s"], "future_requests": used_prediction["future_requests"],
                     "score_s": used_prediction["score_s"]}
    calib_now = dict(router.STATE["calib"])
    log_entry = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "request_tag": body.request_tag,
        "mode": body.mode,
        "collection": body.collection,
        "query": body.query,
        "query_len": len(body.query),
        "k": body.k,
        "backend": backend_used,
        "reload": decision["reload"],
        "reason": reason,
        "gpu_mode": gpu_backend.GPU_MODE,
        "total_matches": answer["total_matches"],
        "gpu_cache_hit": decision["gpu_cache_hit"],
        "evicted": answer["evicted"],
        "predicted_total_s": decision["predicted_total_s"],
        "predicted": predicted,
        "prediction": decision["prediction"],
        "calib": calib_now,
        **timings,
    }
    with LOG_LOCK:
        with open(config.DECISION_LOG, "a") as log_file:
            log_file.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    return {
        "collection": body.collection,
        "query": body.query,
        "total_matches": answer["total_matches"],
        "results": answer["results"],
        "backend": backend_used,
        "reason": reason,
        "gpu_mode": gpu_backend.GPU_MODE,
        "evicted": answer["evicted"],
        "predicted_total_s": decision["predicted_total_s"],
        "predicted": predicted,
        "calib": calib_now,
        "timings": timings,
    }
