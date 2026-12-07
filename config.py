import os
from pathlib import Path


def env_flag(name, default):
    return os.environ.get(name, default) == "1"


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data_store"
RAW_DIR = DATA_DIR / "raw"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
RESULTS_DIR = PROJECT_ROOT / "results"
WORKLOAD_DIR = RESULTS_DIR / "workloads"
PROFILE_CSV = RESULTS_DIR / "profile" / "profile_raw.csv"
TIMING_TABLE_JSON = RESULTS_DIR / "profile" / "timing_table.json"
PROFILE_MEMORY_JSON = RESULTS_DIR / "profile" / "profile_memory.json"
DECISION_LOG = RESULTS_DIR / "logs" / "decisions.jsonl"
EVAL_DIR = RESULTS_DIR / "eval"

SOURCES = [
    {
        "name": "cpython",
        "url": "https://github.com/python/cpython.git",
        "tag": "v3.13.0",
        "license": "PSF-2.0 (Python Software Foundation License)",
        "in_size_snapshots": True,
    },
    {
        "name": "ripgrep",
        "url": "https://github.com/BurntSushi/ripgrep.git",
        "tag": "14.1.1",
        "license": "MIT OR Unlicense",
        "in_size_snapshots": True,
    },
    {
        "name": "django",
        "url": "https://github.com/django/django.git",
        "tag": "5.1",
        "license": "BSD-3-Clause",
        "in_size_snapshots": False,
    },
    {
        "name": "pytorch",
        "url": "https://github.com/pytorch/pytorch.git",
        "tag": "v2.5.0",
        "license": "BSD-3-Clause",
        "in_size_snapshots": False,
    },
    {
        "name": "linux",
        "url": "https://github.com/torvalds/linux.git",
        "tag": "v6.12",
        "license": "GPL-2.0 WITH Linux-syscall-note",
        "in_size_snapshots": False,
    },
]
REPO_COLLECTION_PREFIX = "repo_"

TEXT_EXTENSIONS = [
    ".py", ".pyi", ".c", ".h", ".rs", ".md", ".rst", ".txt",
    ".toml", ".yml", ".yaml", ".cfg", ".ini", ".sh", ".html", ".css", ".js",
]
REPO_EXTRA_EXTENSIONS = [".cpp", ".cc", ".hpp", ".cu", ".cuh"]
MAX_FILE_BYTES = 2 * 1024 * 1024

SNAPSHOT_SIZES = {
    "10mb": 10 * 1024 * 1024,
    "100mb": 100 * 1024 * 1024,
    "1gb": 1024 * 1024 * 1024,
}
SNAPSHOT_SEED = 6893

DEFAULT_K = 20
MAX_K = 1000

CPU_WORKERS = int(os.environ.get("CPU_WORKERS", "2"))
RG_THREADS = int(os.environ.get("RG_THREADS", "4"))
RG_BINARY = os.environ.get("RG_BINARY", "rg")

ALLOW_SIMULATED_GPU = env_flag("ALLOW_SIMULATED_GPU", "1")
SIMULATED_GPU_MEMORY_BYTES = 16 * 1024 ** 3

GPU_MEMORY_FACTOR = 1.5

GPU_VRAM_BUDGET_MB = int(os.environ.get("GPU_VRAM_BUDGET_MB", "0"))

GPU_GC_ON_EVICT = env_flag("GPU_GC_ON_EVICT", "1")

ONLINE_CALIB = env_flag("ONLINE_CALIB", "1")
ONLINE_CALIB_ALPHA = float(os.environ.get("ONLINE_CALIB_ALPHA", "0.1"))

ROUTER_AMORTIZE = env_flag("ROUTER_AMORTIZE", "1")
ROUTER_RATE_WINDOW_S = float(os.environ.get("ROUTER_RATE_WINDOW_S", "30"))
ROUTER_HORIZON_S = float(os.environ.get("ROUTER_HORIZON_S", "10"))

SERVICE_HOST = os.environ.get("SERVICE_HOST", "127.0.0.1")
SERVICE_PORT = int(os.environ.get("SERVICE_PORT", "8000"))
SERVICE_URL = f"http://{SERVICE_HOST}:{SERVICE_PORT}"
