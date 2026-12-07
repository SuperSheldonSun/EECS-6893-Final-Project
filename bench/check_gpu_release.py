import argparse
import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from search import gpu_backend

parser = argparse.ArgumentParser()
parser.add_argument("--collection", default="100mb")
parser.add_argument("--rounds", type=int, default=3)
args = parser.parse_args()

report_lines = []
if gpu_backend.GPU_MODE != "cudf":
    report_lines.append(f"GPU_MODE={gpu_backend.GPU_MODE}, not a real GPU; keeping gc.collect() by default")
    decision = "1"
else:
    config.GPU_GC_ON_EVICT = False
    gpu_backend.set_budget_mb(None)
    gpu_backend.unload_collection()
    gc.collect()
    gpu_backend.cupy.get_default_memory_pool().free_all_blocks()

    worst_ratio = 1.0
    for round_index in range(args.rounds):
        free_before, _ = gpu_backend.gpu_memory_info()
        gpu_backend.load_collection(args.collection)
        free_loaded, _ = gpu_backend.gpu_memory_info()
        used_bytes = free_before - free_loaded

        release_start = time.perf_counter()
        gpu_backend.unload_collection()
        gpu_backend.synchronize()
        release_no_gc_s = time.perf_counter() - release_start
        free_after_no_gc, _ = gpu_backend.gpu_memory_info()
        if used_bytes > 0:
            returned_ratio = (free_after_no_gc - free_loaded) / used_bytes
        else:
            returned_ratio = 1.0

        gc_start = time.perf_counter()
        gc.collect()
        gc_s = time.perf_counter() - gc_start
        free_after_gc, _ = gpu_backend.gpu_memory_info()

        worst_ratio = min(worst_ratio, returned_ratio)
        report_lines.append(f"round {round_index}: used {used_bytes / 2**20:.0f} MiB; "
                            f"release without gc took {release_no_gc_s * 1000:.1f} ms and returned {returned_ratio * 100:.1f}%; "
                            f"gc.collect() then took {gc_s * 1000:.1f} ms and returned another {(free_after_gc - free_after_no_gc) / 2**20:.0f} MiB")

    if worst_ratio >= 0.95:
        decision = "0"
        report_lines.append("Conclusion: VRAM is returned without gc.collect(), GPU_GC_ON_EVICT=0")
    else:
        decision = "1"
        report_lines.append("Conclusion: VRAM is NOT returned without gc.collect(), GPU_GC_ON_EVICT=1")

report_text = "\n".join(report_lines)
print(report_text, file=sys.stderr)
(config.RESULTS_DIR / "env").mkdir(parents=True, exist_ok=True)
(config.RESULTS_DIR / "env" / "gpu_release_check.txt").write_text(report_text + "\n")
print(decision)
