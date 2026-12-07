import json
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from router import router
from search import catalog
from search import gpu_backend

FAKE_TABLE = {
    "exec": [],
    "exec_all_lengths": [
        {"backend": "cpu", "collection_bytes": 10 * 2**20, "median_s": 0.010},
        {"backend": "cpu", "collection_bytes": 100 * 2**20, "median_s": 0.100},
        {"backend": "gpu", "collection_bytes": 10 * 2**20, "median_s": 0.020},
        {"backend": "gpu", "collection_bytes": 100 * 2**20, "median_s": 0.010},
    ],
    "gpu_load": [
        {"collection_bytes": 10 * 2**20, "median_s": 0.050},
        {"collection_bytes": 100 * 2**20, "median_s": 0.500},
    ],
    "size_threshold_bytes": 100 * 2**20,
}


def setup_fake_state():
    catalog.MANIFEST_CACHE[str(catalog.collection_dir("fake_small"))] = {"text_bytes": 10 * 2**20}
    catalog.MANIFEST_CACHE[str(catalog.collection_dir("fake_mid"))] = {"text_bytes": 50 * 2**20}
    catalog.MANIFEST_CACHE[str(catalog.collection_dir("fake_big"))] = {"text_bytes": 100 * 2**20}
    catalog.MANIFEST_CACHE[str(catalog.collection_dir("fake_huge"))] = {"text_bytes": 100 * 2**30}
    gpu_backend.unload_collection()
    gpu_backend.set_budget_mb(None)
    router.reset_state(online_calib=True, amortize=True)
    router.STATE["table"] = FAKE_TABLE


def test_small_collection_goes_cpu():
    setup_fake_state()
    decision = router.decide("auto", "fake_small", 6)
    assert decision["backend"] == "cpu"


def test_big_collection_not_resident_goes_cpu_because_of_load():
    setup_fake_state()
    decision = router.decide("auto", "fake_big", 6)
    assert decision["backend"] == "cpu"
    assert abs(decision["prediction"]["gpu"]["load_s"] - 0.5) < 1e-9


def test_big_collection_resident_goes_gpu():
    setup_fake_state()
    router.STATE["gpu_plan"] = {"fake_big": 1}
    decision = router.decide("auto", "fake_big", 6)
    assert decision["backend"] == "gpu"
    assert decision["prediction"]["gpu"]["load_s"] == 0.0


def test_long_gpu_queue_pushes_to_cpu():
    setup_fake_state()
    router.STATE["gpu_plan"] = {"fake_big": 1}
    for job_index in range(20):
        router.STATE["jobs"][job_index] = {"backend": "gpu", "collection": "fake_big", "predicted_service_s": 0.010,
                                           "enqueued_at": time.perf_counter(), "started_at": None}
    decision = router.decide("auto", "fake_big", 6)
    assert abs(decision["prediction"]["gpu"]["wait_s"] - 0.200) < 1e-6
    assert decision["backend"] == "cpu"


def test_cpu_wait_uses_multiple_workers():
    setup_fake_state()
    now = time.perf_counter()
    for job_index in range(config.CPU_WORKERS):
        router.STATE["jobs"][job_index] = {"backend": "cpu", "collection": "fake_big", "predicted_service_s": 0.100,
                                           "enqueued_at": now, "started_at": now}
    wait_with_full_workers = router.estimate_wait("cpu", now)
    assert abs(wait_with_full_workers - 0.100) < 1e-6
    router.STATE["jobs"].pop(0)
    assert router.estimate_wait("cpu", now) == 0.0


def test_too_big_for_gpu_falls_back():
    setup_fake_state()
    for mode in ["auto", "gpu", "gpu_reload", "size"]:
        decision = router.decide(mode, "fake_huge", 6)
        assert decision["backend"] == "cpu", mode


def test_size_routing():
    setup_fake_state()
    assert router.decide("size", "fake_small", 6)["backend"] == "cpu"
    assert router.decide("size", "fake_big", 6)["backend"] == "gpu"


def test_lru_eviction_in_plan():
    setup_fake_state()
    gpu_backend.set_budget_mb(230)
    for name in ["fake_big", "fake_small", "fake_big"]:
        router.register(router.decide("gpu", name, 6))
    assert sorted(router.STATE["gpu_plan"]) == ["fake_big", "fake_small"]
    hit_decision = router.decide("gpu", "fake_small", 6)
    assert hit_decision["gpu_cache_hit"] is True
    assert hit_decision["prediction"]["gpu"]["load_s"] == 0.0
    mid_decision = router.decide("gpu", "fake_mid", 6)
    assert mid_decision["gpu_cache_hit"] is False
    assert mid_decision["gpu_victims"] == ["fake_small"]
    router.register(mid_decision)
    assert sorted(router.STATE["gpu_plan"]) == ["fake_big", "fake_mid"]


def test_budget_smaller_than_collection_falls_back():
    setup_fake_state()
    gpu_backend.set_budget_mb(100)
    for mode in ["auto", "gpu", "size"]:
        assert router.decide(mode, "fake_big", 6)["backend"] == "cpu", mode
    assert router.decide("gpu", "fake_mid", 6)["backend"] == "gpu"


def test_plan_matches_backend_cache(tmp_path):
    setup_fake_state()
    original_snapshot_dir = config.SNAPSHOT_DIR
    config.SNAPSHOT_DIR = tmp_path
    try:
        fake_sizes_mib = {"repo_a": 10, "repo_b": 40, "repo_c": 60, "repo_d": 100}
        for name, size_mib in fake_sizes_mib.items():
            folder = tmp_path / name
            (folder / "files").mkdir(parents=True)
            (folder / "files" / "x.txt").write_text("hello world\n")
            lines_schema = pa.schema([("file_id", pa.int32()), ("line_no", pa.int32()), ("text", pa.string())])
            pq.write_table(pa.table({"file_id": [0], "line_no": [1], "text": ["hello world"]}, schema=lines_schema), folder / "lines.parquet")
            pq.write_table(pa.table({"file_id": pa.array([0], pa.int32()), "path": ["x.txt"]}), folder / "files.parquet")
            (folder / "manifest.json").write_text(json.dumps({"name": name, "text_bytes": size_mib * 2**20}))
        gpu_backend.set_budget_mb(200)
        sequence = ["repo_a", "repo_b", "repo_c", "repo_a", "repo_d", "repo_b", "repo_a", "repo_c", "repo_d", "repo_d", "repo_a"]
        for name in sequence:
            with router.LOCK:
                router.register(router.decide("gpu", name, 5))
            answer = gpu_backend.search_gpu(name, "hello", 1)
            assert answer["total_matches"] == 1
            assert sorted(router.STATE["gpu_plan"]) == sorted(gpu_backend.CACHE), name
            assert gpu_backend.cache_used_bytes() <= gpu_backend.budget_bytes()
    finally:
        config.SNAPSHOT_DIR = original_snapshot_dir
        gpu_backend.unload_collection()


def test_sync_plan_after_gpu_failure():
    setup_fake_state()
    router.register(router.decide("gpu", "fake_big", 6))
    assert "fake_big" in router.STATE["gpu_plan"]
    router.sync_plan_from_cache()
    assert router.STATE["gpu_plan"] == {}


def test_online_calibration_is_additive():
    setup_fake_state()
    router.STATE["gpu_plan"] = {"fake_big": 1}
    for repeat in range(100):
        router.record_observation("gpu", 0.010, 0.014)
    assert abs(router.STATE["calib"]["gpu_exec"] - 0.004) < 1e-4
    decision = router.decide("gpu", "fake_big", 6)
    assert abs(decision["prediction"]["gpu"]["exec_s"] - 0.014) < 1e-4
    assert decision["prediction"]["gpu"]["raw_exec_s"] == 0.010


def test_online_calibration_can_be_turned_off():
    setup_fake_state()
    router.STATE["online_calib"] = False
    router.record_observation("gpu", 0.010, 0.014)
    assert router.STATE["calib"]["gpu_exec"] == 0.0


def add_recent_arrivals(collection_name, count):
    now = time.perf_counter()
    router.STATE["arrivals"][collection_name] = []
    for index in range(count):
        router.STATE["arrivals"][collection_name].append(now - 0.1 * (index + 1))


def test_amortize_loads_hot_collection():
    setup_fake_state()
    add_recent_arrivals("fake_big", 30)
    decision = router.decide("auto", "fake_big", 6)
    assert decision["backend"] == "gpu"
    gpu_prediction = decision["prediction"]["gpu"]
    assert abs(gpu_prediction["future_requests"] - 10.0) < 1e-9
    assert abs(gpu_prediction["score_s"] - (0.5 / 11 + 0.010)) < 1e-6
    assert abs(gpu_prediction["total_s"] - 0.510) < 1e-3


def test_amortize_can_be_turned_off():
    setup_fake_state()
    router.STATE["amortize"] = False
    add_recent_arrivals("fake_big", 30)
    decision = router.decide("auto", "fake_big", 6)
    assert decision["backend"] == "cpu"
    assert decision["prediction"]["gpu"]["score_s"] == decision["prediction"]["gpu"]["total_s"]


def test_amortize_only_affects_auto():
    setup_fake_state()
    add_recent_arrivals("fake_big", 30)
    decision = router.decide("size", "fake_big", 6)
    assert decision["prediction"]["gpu"]["future_requests"] == 0.0
    assert decision["prediction"]["gpu"]["score_s"] == decision["prediction"]["gpu"]["total_s"]


def test_eviction_penalty_protects_hot_victim():
    setup_fake_state()
    gpu_backend.set_budget_mb(200)
    router.STATE["gpu_plan"] = {"fake_mid": 1}
    router.STATE["plan_counter"] = 1
    add_recent_arrivals("fake_big", 15)
    cold_victim_decision = router.decide("auto", "fake_big", 6)
    assert cold_victim_decision["gpu_victims"] == ["fake_mid"]
    assert cold_victim_decision["prediction"]["gpu"]["penalty_s"] == 0.0
    assert cold_victim_decision["backend"] == "gpu"

    setup_fake_state()
    gpu_backend.set_budget_mb(200)
    router.STATE["gpu_plan"] = {"fake_mid": 1}
    router.STATE["plan_counter"] = 1
    add_recent_arrivals("fake_big", 15)
    add_recent_arrivals("fake_mid", 30)
    hot_victim_decision = router.decide("auto", "fake_big", 6)
    assert hot_victim_decision["prediction"]["gpu"]["penalty_s"] > 0.04
    assert hot_victim_decision["backend"] == "cpu"


def test_old_arrivals_are_dropped():
    setup_fake_state()
    now = time.perf_counter()
    router.STATE["arrivals"]["fake_big"] = [now - config.ROUTER_RATE_WINDOW_S - 5.0, now - 1.0]
    router.decide("auto", "fake_small", 6)
    assert len(router.STATE["arrivals"]["fake_big"]) == 1
    assert len(router.STATE["arrivals"]["fake_small"]) == 1
    assert abs(router.expected_future_requests("fake_big") - config.ROUTER_HORIZON_S / config.ROUTER_RATE_WINDOW_S) < 1e-9
