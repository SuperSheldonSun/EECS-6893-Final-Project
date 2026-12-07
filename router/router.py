import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from router import timing_table
from search import catalog
from search import gpu_backend

MODES = ["cpu", "gpu_reload", "gpu", "size", "auto"]
WORKER_COUNT = {"cpu": config.CPU_WORKERS, "gpu": 1}

LOCK = threading.Lock()
STATE = {
    "jobs": {},
    "next_job_id": 0,
    "gpu_plan": {},
    "plan_counter": 0,
    "table": None,
    "calib": {"cpu_exec": 0.0, "gpu_exec": 0.0, "gpu_load": 0.0},
    "online_calib": config.ONLINE_CALIB,
    "arrivals": {},
    "amortize": config.ROUTER_AMORTIZE,
}


def reload_timing_table():
    if config.TIMING_TABLE_JSON.exists():
        STATE["table"] = timing_table.load_table()
    else:
        STATE["table"] = None


def reset_state(online_calib=None, amortize=None):
    STATE["jobs"] = {}
    STATE["gpu_plan"] = {}
    STATE["plan_counter"] = 0
    STATE["calib"] = {"cpu_exec": 0.0, "gpu_exec": 0.0, "gpu_load": 0.0}
    STATE["arrivals"] = {}
    if online_calib is not None:
        STATE["online_calib"] = online_calib
    if amortize is not None:
        STATE["amortize"] = amortize
    gpu_backend.reload_measured_sizes()
    reload_timing_table()


def sync_plan_from_cache():
    STATE["gpu_plan"] = {}
    for name, entry in gpu_backend.CACHE.items():
        STATE["gpu_plan"][name] = entry["last_used"]
    STATE["plan_counter"] = max([0] + list(STATE["gpu_plan"].values()))


def estimate_wait(backend, now):
    worker_free_at = [0.0] * WORKER_COUNT[backend]
    running_remaining = []
    queued_jobs = []
    for job in STATE["jobs"].values():
        if job["backend"] != backend:
            continue
        if job["started_at"] is None:
            queued_jobs.append((job["enqueued_at"], job["predicted_service_s"]))
        else:
            time_spent = now - job["started_at"]
            running_remaining.append(max(0.0, job["predicted_service_s"] - time_spent))

    running_remaining.sort(reverse=True)
    for index in range(min(len(running_remaining), len(worker_free_at))):
        worker_free_at[index] = running_remaining[index]

    queued_jobs.sort()
    for enqueued_at, service_seconds in queued_jobs:
        earliest_index = worker_free_at.index(min(worker_free_at))
        worker_free_at[earliest_index] += service_seconds
    return min(worker_free_at)


def plan_victims(collection_name):
    plan = STATE["gpu_plan"]
    if collection_name in plan:
        return True, []

    needed_bytes = gpu_backend.collection_gpu_bytes(collection_name)
    limit_bytes = gpu_backend.budget_bytes()
    remaining = dict(plan)
    used_bytes = sum(gpu_backend.collection_gpu_bytes(name) for name in remaining)

    victims = []
    while len(remaining) > 0 and used_bytes + needed_bytes > limit_bytes:
        victim_name = min(remaining, key=lambda name: remaining[name])
        used_bytes -= gpu_backend.collection_gpu_bytes(victim_name)
        del remaining[victim_name]
        victims.append(victim_name)
    return False, victims


def gpu_can_hold(collection_name):
    if not gpu_backend.gpu_available():
        return False, "gpu unavailable"
    needed_bytes = gpu_backend.collection_gpu_bytes(collection_name)
    limit_bytes = gpu_backend.budget_bytes()
    if needed_bytes > limit_bytes:
        return False, f"collection needs ~{needed_bytes / 2**20:.0f} MiB, VRAM budget is {limit_bytes / 2**20:.0f} MiB"
    return True, "fits"


def drop_old_arrivals(now):
    for name in list(STATE["arrivals"]):
        recent_times = [t for t in STATE["arrivals"][name] if now - t <= config.ROUTER_RATE_WINDOW_S]
        if len(recent_times) == 0:
            del STATE["arrivals"][name]
        else:
            STATE["arrivals"][name] = recent_times


def expected_future_requests(collection_name):
    recent_count = len(STATE["arrivals"].get(collection_name, []))
    return recent_count * config.ROUTER_HORIZON_S / config.ROUTER_RATE_WINDOW_S


def collection_text_bytes(collection_name):
    return catalog.load_manifest(collection_name)["text_bytes"]


def predict_cpu(table, collection_bytes, query_length, now):
    wait = estimate_wait("cpu", now)
    raw_exec = timing_table.predict_exec(table, "cpu", collection_bytes, query_length)
    exec_time = max(0.0, raw_exec + STATE["calib"]["cpu_exec"])
    total = wait + exec_time
    return {"wait_s": wait, "evict_s": 0.0, "load_s": 0.0, "exec_s": exec_time,
            "raw_switch_s": 0.0, "raw_exec_s": raw_exec, "total_s": total,
            "penalty_s": 0.0, "future_requests": 0.0, "score_s": total}


def predict_gpu(table, mode, collection_name, collection_bytes, query_length, cache_hit, victims, use_amortize, now):
    calib = STATE["calib"]
    wait = estimate_wait("gpu", now)

    evict = 0.0
    raw_load = 0.0
    if mode == "gpu_reload":
        raw_load = timing_table.predict_load(table, collection_bytes)
    elif not cache_hit:
        raw_load = timing_table.predict_load(table, collection_bytes)
        for victim_name in victims:
            evict += timing_table.predict_unload(table, collection_text_bytes(victim_name))
    raw_switch = evict + raw_load
    load = raw_load
    if raw_switch > 0:
        load = max(0.0, raw_load + calib["gpu_load"])

    raw_exec = timing_table.predict_exec(table, "gpu", collection_bytes, query_length)
    exec_time = max(0.0, raw_exec + calib["gpu_exec"])
    total = wait + evict + load + exec_time

    penalty = 0.0
    future_requests = 0.0
    score = total
    if use_amortize and raw_switch > 0:
        for victim_name in victims:
            victim_reload = max(0.0, timing_table.predict_load(table, collection_text_bytes(victim_name)) + calib["gpu_load"])
            penalty += victim_reload * min(1.0, expected_future_requests(victim_name))
        future_requests = expected_future_requests(collection_name)
        amortized_switch = (evict + load + penalty) / (1.0 + future_requests)
        score = wait + amortized_switch + exec_time

    return {"wait_s": wait, "evict_s": evict, "load_s": load, "exec_s": exec_time,
            "raw_switch_s": raw_switch, "raw_exec_s": raw_exec, "total_s": total,
            "penalty_s": penalty, "future_requests": future_requests, "score_s": score}


def choose_size_mode(table, collection_bytes, gpu_fits, fit_reason):
    threshold = None
    if table is not None:
        threshold = table["size_threshold_bytes"]

    if threshold is not None and collection_bytes >= threshold and gpu_fits:
        return "gpu", f"size {collection_bytes / 2**20:.0f} MiB >= threshold {threshold / 2**20:.0f} MiB"
    if threshold is None:
        return "cpu", "size routing: GPU never faster in calibration (or no table)"
    if not gpu_fits:
        return "cpu", f"size routing CPU fallback: {fit_reason}"
    return "cpu", f"size {collection_bytes / 2**20:.0f} MiB < threshold {threshold / 2**20:.0f} MiB"


def choose_auto_mode(table, prediction, fit_reason, victims):
    cpu = prediction["cpu"]
    gpu = prediction["gpu"]
    backend = "cpu"
    if table is None:
        reason = "auto: no timing table, default CPU"
    elif gpu is None:
        reason = f"auto: CPU fallback ({fit_reason})"
    elif gpu["score_s"] < cpu["score_s"]:
        backend = "gpu"
        reason = f"auto: gpu {gpu['score_s'] * 1000:.1f} ms < cpu {cpu['score_s'] * 1000:.1f} ms"
    else:
        reason = f"auto: cpu {cpu['score_s'] * 1000:.1f} ms <= gpu {gpu['score_s'] * 1000:.1f} ms"

    if gpu is not None and gpu["score_s"] != gpu["total_s"]:
        reason += (f" (gpu switch amortized over {1.0 + gpu['future_requests']:.1f} requests,"
                   f" eviction penalty {gpu['penalty_s'] * 1000:.1f} ms)")
    if gpu is not None and len(victims) > 0:
        reason += f" (gpu would evict {', '.join(victims)})"
    return backend, reason


def decide(mode, collection_name, query_length):
    now = time.perf_counter()
    table = STATE["table"]
    collection_bytes = collection_text_bytes(collection_name)
    gpu_fits, fit_reason = gpu_can_hold(collection_name)
    cache_hit, victims = plan_victims(collection_name)
    drop_old_arrivals(now)
    use_amortize = mode == "auto" and STATE["amortize"]

    prediction = {"cpu": None, "gpu": None}
    if table is not None:
        prediction["cpu"] = predict_cpu(table, collection_bytes, query_length, now)
        if gpu_fits:
            prediction["gpu"] = predict_gpu(table, mode, collection_name, collection_bytes, query_length,
                                            cache_hit, victims, use_amortize, now)

    reload = False
    if mode == "cpu":
        backend, reason = "cpu", "mode=cpu"
    elif mode in ("gpu", "gpu_reload"):
        if gpu_fits:
            backend, reason = "gpu", f"mode={mode}"
            reload = mode == "gpu_reload"
        else:
            backend, reason = "cpu", f"mode={mode} but CPU fallback: {fit_reason}"
    elif mode == "size":
        backend, reason = choose_size_mode(table, collection_bytes, gpu_fits, fit_reason)
    else:
        backend, reason = choose_auto_mode(table, prediction, fit_reason, victims)

    STATE["arrivals"].setdefault(collection_name, []).append(now)

    chosen = prediction[backend]
    predicted_service = 0.0
    predicted_total = None
    if chosen is not None:
        predicted_service = chosen["evict_s"] + chosen["load_s"] + chosen["exec_s"]
        predicted_total = chosen["total_s"]

    return {
        "backend": backend,
        "reload": reload,
        "reason": reason,
        "collection": collection_name,
        "collection_bytes": collection_bytes,
        "gpu_cache_hit": cache_hit,
        "gpu_victims": victims,
        "predicted_service_s": predicted_service,
        "predicted_total_s": predicted_total,
        "prediction": prediction,
    }


def register(decision):
    job_id = STATE["next_job_id"]
    STATE["next_job_id"] += 1
    STATE["jobs"][job_id] = {
        "backend": decision["backend"],
        "collection": decision["collection"],
        "predicted_service_s": decision["predicted_service_s"],
        "enqueued_at": time.perf_counter(),
        "started_at": None,
    }
    if decision["backend"] == "gpu" and not decision["reload"]:
        cache_hit, victims = plan_victims(decision["collection"])
        for victim_name in victims:
            del STATE["gpu_plan"][victim_name]
        STATE["plan_counter"] += 1
        STATE["gpu_plan"][decision["collection"]] = STATE["plan_counter"]
    return job_id


def moving_average(old_value, new_value):
    alpha = config.ONLINE_CALIB_ALPHA
    return (1.0 - alpha) * old_value + alpha * new_value


def record_observation(backend, raw_exec_s, actual_exec_s, raw_switch_s=0.0, actual_switch_s=0.0):
    with LOCK:
        if not STATE["online_calib"]:
            return
        exec_key = backend + "_exec"
        STATE["calib"][exec_key] = moving_average(STATE["calib"][exec_key], actual_exec_s - raw_exec_s)
        if backend == "gpu" and raw_switch_s > 0 and actual_switch_s > 0:
            STATE["calib"]["gpu_load"] = moving_average(STATE["calib"]["gpu_load"], actual_switch_s - raw_switch_s)


def mark_started(job_id):
    with LOCK:
        STATE["jobs"][job_id]["started_at"] = time.perf_counter()


def mark_finished(job_id):
    with LOCK:
        STATE["jobs"].pop(job_id, None)


def queue_snapshot():
    now = time.perf_counter()
    with LOCK:
        snapshot = {}
        for backend in ["cpu", "gpu"]:
            queued = 0
            running = 0
            for job in STATE["jobs"].values():
                if job["backend"] != backend:
                    continue
                if job["started_at"] is None:
                    queued += 1
                else:
                    running += 1
            snapshot[backend] = {"queued": queued, "running": running, "workers": WORKER_COUNT[backend],
                                 "estimated_wait_s": estimate_wait(backend, now)}
        snapshot["gpu_plan"] = sorted(STATE["gpu_plan"], key=lambda name: STATE["gpu_plan"][name])
        snapshot["calib"] = dict(STATE["calib"])
        snapshot["online_calib"] = STATE["online_calib"]
        snapshot["amortize"] = STATE["amortize"]
        drop_old_arrivals(now)
        snapshot["recent_requests"] = {name: len(times) for name, times in STATE["arrivals"].items()}
    return snapshot


reload_timing_table()
