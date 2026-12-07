# VRAM-Aware CPU/GPU Routing for LLM Agent Text Search

EECS 6893 Big Data Analytics · Final Project

LLM agents (coding assistants, ops agents and so on) search code and logs for exact text very often, and their searches tend to come in bursts. In this project we built a search service that runs on one machine and has two ways to run a search: **ripgrep on the CPU** and **cuDF on the GPU**. For every request, a router predicts which of the two will finish first and sends the request there. We assume the GPU is shared with other work (for example LLM inference), so the search service only gets a fixed slice of GPU memory (a **VRAM budget**) and has to decide which collections to keep in it.

In short: the agent only says *what* to search, and the service decides *where* to search.

---

## Contents

1. [Motivation](#1-motivation)
2. [System design](#2-system-design)
3. [Data and workloads](#3-data-and-workloads)
4. [Experiment design](#4-experiment-design)
5. [Results](#5-results)
6. [Code structure](#6-code-structure)

---

## 1. Motivation

Agents call their search tool a lot: to find where a function is defined, which files contain an error message, or where a request ID shows up in the logs. Agent search is different from human search in three ways:

- **Many requests, in bursts**: one task can send dozens of searches in a row, and several agents working at once add up.
- **Lots of varied data**: searches hit several repos and log collections, from a few MB to several GB.
- **Latency matters**: every search blocks the agent's reasoning loop, so slow search means a slow task.

These match the three V's of big data: Volume, Variety and Velocity. Our question is: **on a server with a GPU, how can we give agents fast and stable text search?**

### CPU and GPU each have weak spots

| | CPU (ripgrep) | GPU (cuDF) |
|---|---|---|
| Cost of scanning | Grows with collection size, limited by the number of cores | Very low once the data is in GPU memory |
| Fixed cost | None | The collection must first be loaded into GPU memory, and other collections may have to be evicted to make room |
| Parallelism | `CPU_WORKERS` processes at once | One query at a time (a single GPU worker) |
| Memory | The OS page cache | A limited VRAM budget |

Our measurements on an NVIDIA L4 (Section 5) show this clearly:

- On a 1 GiB collection, the CPU's median latency (P50) is 7.6 s, while the GPU with the data already in memory takes 22 ms.
- A GPU that reloads the data for every request has a median latency of 204 ms on a 100 MB collection at 16 requests/s, compared with 16 ms when the data stays in GPU memory.
- For a small collection that is not in GPU memory yet, the CPU is faster: searching `repo_ripgrep` takes 9 ms on the CPU, while loading it into GPU memory alone takes 17 ms.

So no single fixed choice is best. The right choice depends on the request.

### GPU memory is shared

In a real deployment most of the GPU memory is already used by LLM inference (model weights and KV cache), so the search service only gets a small budget. Agents often touch several repos at once, and together these can be bigger than the budget. Sending everything to the GPU then causes constant loading and evicting ("thrashing"), and routing only by collection size ignores the queues and what is already in GPU memory.

That is why our router looks at three things for every request: **how long each backend's queue is**, **what is in GPU memory right now (and what loading this collection would push out)**, and **how long the query itself takes on each backend**.

We use **ripgrep** because it is one of the fastest text search tools and real coding agents already use it, which makes it a fair CPU baseline. We use **cuDF** because it can keep a whole column of text in GPU memory and match it in parallel, which is the most direct way to search text on a GPU.

## 2. System design

### Architecture

```mermaid
flowchart LR
    A[Agent / benchmark client] -->|POST /search| S[FastAPI service]
    S --> R{Router}
    TT[(Timing table<br/>offline profiling)] --> R
    OC[(Online calibration<br/>moving average of errors)] --> R
    GP[(gpu_plan<br/>predicted GPU cache)] --> R
    R -->|cpu| CQ[CPU thread pool<br/>CPU_WORKERS threads]
    R -->|gpu| GQ[GPU thread pool<br/>1 thread]
    CQ --> RG[ripgrep<br/>files on disk]
    GQ --> C[GPU cache<br/>LRU within the budget]
    C --> CU[cuDF str.contains<br/>text lines in GPU memory]
    RG --> S
    CU --> S
    S -->|measured times| OC
    S --> L[(Decision log)]
```

### How a request is handled

1. The service checks the request (the collection exists, the query is a single non-empty line, `k` and `mode` are valid).
2. The router predicts when each backend would finish, picks one, and adds the job to that backend's queue.
3. The job runs. A GPU job loads the collection if needed (evicting the least recently used collections to stay within the budget), searches it, and copies only the first *K* matching lines back. If a GPU job fails, the request is sent to the CPU instead.
4. The measured times are fed back to the router so it can correct its future predictions.
5. The service returns the results, the chosen backend, the reason for the choice, and a breakdown of where the time went (queue, evict, load, search, result handling).

### How the router decides

For each request the router estimates the finish time on each backend:

- **CPU**: time waiting in the CPU queue + search time.
- **GPU**: time waiting in the GPU queue + time to evict other collections (if needed) + time to load this collection (if it is not in GPU memory yet) + search time.

The search and load times come from a lookup table built by profiling each backend ahead of time. While the service runs, the router also keeps a moving average of how far off its predictions were and adds that correction to later predictions (**online calibration**).

The `auto` strategy also uses **switch-cost amortization**: if a collection has been requested a lot in the last 30 seconds, the cost of loading it is shared among the requests expected to follow, so a small but popular collection does get loaded. If loading it would evict another collection that is also likely to be needed soon, the cost of reloading that collection later is added as a penalty.

### The five strategies we compare

| `mode` | Strategy |
|---|---|
| `cpu` | CPU only |
| `gpu_reload` | GPU only, reloading the data for every request |
| `gpu` | GPU only, keeping collections in GPU memory (LRU within the budget) |
| `size` | GPU if the collection is at least a size threshold found during profiling, otherwise CPU |
| `auto` | **Our policy**: pick the backend with the lower predicted cost |

Every strategy that uses the GPU falls back to the CPU when a collection does not fit in the budget or the GPU job fails.

### Correctness

All backends must return exactly the same number of matches and the same first *K* lines. To make this true, every file is cleaned the same way when the data is prepared (UTF-8 only, line endings unified), and results are always sorted by file and line number. Our tests compare the CPU backend, the GPU backend (with and without reloading) and a simple Python reference on a set of tricky cases and on a real 10 MiB snapshot. Other tests check the router's queue estimates, cache predictions, LRU eviction, fallbacks, online calibration and amortization.

## 3. Data and workloads

### Collections

All source code is pinned to a fixed release, and each collection records its exact commit and license.

**Size-based collections** are built from CPython `v3.13.0` and ripgrep `14.1.1` (76.7 MiB of unique text after filtering). Files are shuffled with a fixed seed and added until the target size is reached. When the target is bigger than the available text, files are added again under a `copyN/` prefix.

| Collection | Files | Lines | Text size |
|---|---:|---:|---:|
| `10mb` | 577 | 312,703 | 10.1 MiB |
| `100mb` | 5,331 | 3,049,270 | 100.1 MiB |
| `1gb` | 53,608 | 31,093,941 | 1.0 GiB |

**Per-repo collections**: each collection is one complete repository with no duplicate files (C++ and CUDA sources included).

| Collection | Source | Text size |
|---|---|---:|
| `repo_ripgrep` | ripgrep 14.1.1 | 1.9 MiB |
| `repo_django` | Django 5.1 | 24.6 MiB |
| `repo_cpython` | CPython v3.13.0 | 75.0 MiB |
| `repo_pytorch` | PyTorch v2.5.0 | 108.9 MiB |
| `repo_linux` | Linux v6.12 | 985.0 MiB |

### Workloads

We generate synthetic, seeded streams of agent search requests:

- **Arrivals**: random (Poisson) arrivals at a given rate, plus occasional bursts where many requests arrive together.
- **Queries**: three kinds, taken from the collection itself: common words (from the 200 most frequent identifiers), rare snippets (8 to 32 characters that appear at most 20 times), and strings that match nothing.
- **Which collection**: either every request picks a collection at random, or we simulate **several agents**. Each agent picks a repo (popular repos more often, following a Zipf distribution), searches it a few times in a row (5 times on average), then moves on. Because the agents interleave, several repos are in use at the same time, which is exactly when the VRAM budget matters.

The workloads used for profiling and for evaluation always use different seeds, so no evaluation query was seen during profiling.

## 4. Experiment design

The benchmark client replays a workload in "open loop": every request is sent at its scheduled time, without waiting for earlier requests to finish. For each request we record the end-to-end latency, the backend used, the prediction, and the time spent in each stage.

| Experiment | Workload | What we vary | Question |
|---|---|---|---|
| **E1** Baseline comparison | `10mb_r4`, `100mb_r4`, `100mb_r16`, `mixed_r8`, `1gb_r2` | 5 strategies, unlimited VRAM, most used collection preloaded | How do the strategies compare on single and mixed collections? |
| **E2** VRAM budget sweep | 5 repos, 4 agents, Zipf 1.0, 8 requests/s, 3 seeds | 5 strategies × 4 budgets, nothing preloaded | When is VRAM-aware routing better than "put everything on the GPU"? |
| **E3** Online calibration ablation | E2 workload, budget level 3 | Online calibration on / off | Does online calibration improve predictions and decisions? |
| **E4** CPU core sensitivity | `100mb_r4`, `mixed_r8` | 1 vs 2 CPU workers | How much do the results depend on the number of CPU cores? |
| **E5** Amortization ablation | E2 workload | `auto` with amortization off (called `auto-greedy`), 4 budgets | Do amortization and the eviction penalty reduce wrong choices and thrashing? |

The workload names give the collection and the request rate, e.g. `100mb_r16` is the 100 MB collection at 16 requests per second.

The 4 budget levels are computed from the measured GPU memory of each repo, with 5% headroom: (1) everything except the largest repo fits, (2) only the largest repo fits, (3) the two largest fit, (4) everything fits. Strategies that do not depend on the budget (`cpu`, `gpu_reload`) are run once per workload.

**Metrics**: throughput; P50, P95 and P99 end-to-end latency; share of requests sent to the GPU; loads and evictions per minute; average time per stage; prediction error.

## 5. Results

All experiments were run on RunPod: 56,109 requests in total, 0 failed requests, and 0 cases where the CPU and GPU returned different results.

**Environment**: 1 × NVIDIA L4 (24 GB); the container had 5.1 vCPUs (the host showed 48, but only 5.1 could be used); `CPU_WORKERS=2`, `RG_THREADS=2`.

**Do we need `gc.collect()` after eviction?** No. When evicting a 1 GiB collection, 99.7% to 100% of the GPU memory came back within 5 to 6 ms without `gc.collect()`, while one `gc.collect()` call took 34 to 39 ms. So all experiments run without it, which keeps switching collections cheap.

### Profiling

Per collection: text size, measured GPU memory, load time, eviction time, median CPU search time, median GPU search time.

| Collection | Text | GPU memory | Load | Evict | CPU search | GPU search |
|---|---:|---:|---:|---:|---:|---:|
| `repo_ripgrep` | 1.9 MiB | 4 MiB | 17.3 ms | 0.3 ms | 9.4 ms | 2.0 ms |
| `repo_django` | 24.6 MiB | 36 MiB | 20.9 ms | 1.1 ms | 71.7 ms | 14.6 ms |
| `repo_cpython` | 75.0 MiB | 104 MiB | 31.5 ms | 2.6 ms | 74.1 ms | 3.8 ms |
| `repo_pytorch` | 108.9 MiB | 142 MiB | 32.6 ms | 3.5 ms | 163.8 ms | 4.1 ms |
| `repo_linux` | 985.0 MiB | 1338 MiB | 140.4 ms | 7.8 ms | 1175.0 ms | 12.3 ms |
| `10mb` | 10.1 MiB | 16 MiB | 19.6 ms | 0.8 ms | 18.2 ms | 2.2 ms |
| `100mb` | 100.1 MiB | 134 MiB | 35.0 ms | 3.2 ms | 101.2 ms | 3.9 ms |
| `1gb` | 1.0 GiB | 1356 MiB | 149.9 ms | 6.9 ms | 924.0 ms | 11.6 ms |

Loading always takes at least about 17 ms, even for tiny collections, and a collection uses about 1.3 to 1.6 times its text size in GPU memory.

### E1: Baseline comparison

Unlimited VRAM, most used collection preloaded. P50 / P95 in ms.

| Workload | CPU only | GPU reload | GPU resident | Size | **auto** |
|---|---:|---:|---:|---:|---:|
| `10mb_r4` | 27.1 / 81.4 | 37.4 / 218.7 | 11.4 / 55.5 | 11.2 / 56.1 | **11.3 / 50.3** |
| `100mb_r4` | 109.8 / 380.6 | 58.0 / 683.8 | 13.5 / 44.8 | 16.4 / 45.8 | 15.9 / 60.5 |
| `100mb_r16` (bursty) | 1680.7 / 2816.1 | 204.4 / 1406.0 | 16.0 / 117.8 | 15.6 / 106.2 | 15.3 / 110.5 |
| `mixed_r8` | 102.8 / 313.8 | 53.9 / 317.0 | 12.8 / 60.7 | 12.7 / 67.7 | **12.1 / 52.4** |
| `1gb_r2` | 7633.6 / 12456.4 | 176.4 / 1401.4 | 22.3 / 89.1 | 21.8 / 92.1 | 21.3 / 88.6 |

- With plenty of GPU memory, the three strategies that keep data in GPU memory (GPU resident, size, auto) perform about the same. They are 2 to 350 times faster than the CPU and 3 to 13 times faster than reloading every time. The small differences between them are within run-to-run noise.
- On 1 GiB, CPU only cannot keep up (2.0 vs 2.4 queries/s), so requests keep piling up.

### E2: VRAM budget sweep

5 repos, 4 agents, 8 requests/s, nothing preloaded. Average of 3 seeds, P95 in ms.

| Budget | Meaning | GPU resident | Size | **auto** | auto on GPU | Evictions per minute (GPU resident / auto) |
|---|---|---:|---:|---:|---:|---:|
| 301 MiB | everything except linux fits | 6158 | 6179 | 6107 | 86% | 0 / 0 |
| 1405 MiB | only linux fits | 169 ± 36 | 170 ± 37 | **119 ± 29** | 93% | 46.7 / 41.4 |
| 1554 MiB | linux + pytorch | 67 ± 16 | 67 ± 16 | 66 ± 7 | 96% | 18.0 / 16.9 |
| 1706 MiB | everything fits | 34 ± 8 | 36 ± 9 | 43 ± 19 | 96% | 0 / 0 |

The two budget-independent strategies: CPU only had a P95 of 16.5 s and GPU reload had 628 ms.

- **Our policy helps most when memory is tight (1405 MiB)**: P95 is about 30% lower than GPU resident, P99 drops from 287 ms to 189 ms, and there are about 11% fewer evictions. At this budget, every linux request pushes everything else out, and `auto` keeps some small-repo requests on the CPU to avoid that.
- **At 1554 MiB, `auto` ties with GPU resident.**
- **With plenty of memory (1706 MiB), `auto`'s P95 is slightly worse, but not because of routing.** In one seed, the GPU paused for about 1 second (two linux searches took 180–225 ms instead of 12 ms, and later requests queued up behind them). Similar pauses also showed up in other strategies' runs. Without that seed, `auto` is only 0.6 to 1.1 ms slower than GPU resident on average.
- **At 301 MiB, linux does not fit in GPU memory**, so every strategy has to search it on the CPU (about 1.2 s each, plus queueing) and P95 is about 6 s for all of them.

### E3: Online calibration ablation

1554 MiB, 3 seeds.

| | Calibration off | Calibration on |
|---|---:|---:|
| GPU search time prediction error (median) | 40% | **19%** |
| CPU search time prediction error (median) | 26% | **12%** |
| Total time prediction error (median) | 42% | **20%** |
| P95 | 62 ± 13 ms | 66 ± 7 ms |

Online calibration cuts the prediction error roughly in half, mostly because it learns the small fixed overhead of each request (0.3 to 0.6 ms) that the lookup table does not include. It does not improve latency, though: at this budget the decisions are mostly about whether to load a collection and what gets evicted, and a few milliseconds of prediction error do not change those choices.

### E4: CPU core sensitivity

1 vs 2 CPU workers, 2 threads each. P95 in ms.

| Workload | CPU only, 2 workers | CPU only, 1 worker | auto, 2 workers | auto, 1 worker |
|---|---:|---:|---:|---:|
| `100mb_r4` | 380.6 | 871.1 | 60.5 | 58.2 |
| `mixed_r8` | 313.8 | 915.7 | 52.4 | 51.4 |

CPU only gets 2.3 to 2.9 times worse with one fewer worker, while `auto` is barely affected (it uses the GPU almost all the time). So how much faster the GPU looks in E1 depends heavily on the number of CPU cores; our machine had only 5.1 vCPUs.

### E5: Amortization ablation

Same workload as E2. `auto-greedy` is our policy with switch-cost amortization and the eviction penalty turned off. Average of 3 seeds, times in ms.

| Budget | Strategy | Mean | P50 | P95 | P99 | On GPU | Evictions per minute | ripgrep P50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1405 MiB | GPU resident | 41.2 | 19.0 | 169 ± 36 | 287 | 100% | 46.7 | 11.3 |
| | auto-greedy | 35.6 | 20.7 | 124 ± 28 | 182 | 81% | 41.8 | 18.1 |
| | **auto** | **34.0** | 20.1 | **119 ± 29** | 189 | 93% | 41.4 | 12.8 |
| 1554 MiB | GPU resident | 24.0 | 17.5 | 67 ± 16 | 159 | 100% | 18.0 | 11.0 |
| | auto-greedy | 28.5 | 19.9 | 71 ± 18 | 189 | 82% | 16.9 | 17.7 |
| | **auto** | 25.0 | 18.5 | 66 ± 7 | 168 | 96% | 16.9 | 12.3 |
| 1706 MiB | GPU resident | 19.1 | 16.5 | 34 ± 8 | 84 | 100% | 0 | 11.7 |
| | auto-greedy | 22.7 | 19.8 | 40 ± 6 | 87 | 83% | 0 | 18.4 |
| | **auto** | 22.8 | 17.5 | 43 ± 19 | 175 | 96% | 0 | 12.6 |

- **Without amortization, small popular collections never get loaded.** `auto-greedy` sends every `repo_ripgrep` request to the CPU: each time it compares "load 17.3 ms + search 2 ms on the GPU" with "about 12 ms on the CPU" and picks the CPU, never paying the one-time load that would make all later requests faster. Its ripgrep P50 is about 18 ms, compared with about 11 ms for GPU resident.
- **Amortization fixes this.** The share of requests on the GPU goes from 81–83% to 93–96%, and ripgrep's P50 drops to about 12.5 ms, within about 1 ms of GPU resident. With amortization, `auto` also has 3.5 ms lower mean latency than `auto-greedy` at 1554 MiB.
- **When memory is tight**, both versions beat GPU resident by about 30%. Amortization adds only a small extra gain there (P95 119 vs 124 ms), which is within seed-to-seed noise.
- **The eviction penalty made almost no difference** (41.4 vs 41.8 and 16.9 vs 16.9 evictions per minute). In this workload, the collections pushed out were mostly ones that had to be loaded anyway (like linux) or that were not needed again soon.

### Takeaways

1. When the data is already in GPU memory, the GPU is 2 to 350 times faster than the CPU, so keeping collections resident in GPU memory is already a strong baseline.
2. Our policy is most useful when GPU memory is tight and collections keep pushing each other out: P95 and mean latency are about 30% lower than putting everything on the GPU. With plenty of memory, it ties with the GPU-only strategies.
3. Switch-cost amortization is needed so that small but popular collections still get loaded into GPU memory.
4. Online calibration cuts prediction error by about half but does not measurably change latency, and the eviction penalty had no effect on this workload.
5. The remaining tail latency comes mostly from occasional GPU pauses, not from routing decisions.

## 6. Code structure

```
config.py                    paths, data sources, snapshot sizes, service and router settings
data/prepare_corpus.py       download pinned source code, clean the text, build snapshots
search/catalog.py            collection manifests and file id ↔ path lookup
search/cpu_backend.py        ripgrep backend
search/gpu_backend.py        cuDF backend and GPU cache (simulated with pandas when there is no GPU)
search/reference.py          plain Python reference search
router/timing_table.py       profiling data → lookup table; load / evict / search time predictions
router/router.py             queue model, gpu_plan, online calibration, amortization, strategy choice
service/app.py               FastAPI search service
dashboard/app.py             Streamlit dashboard
bench/workload_gen.py        seeded workload generator (Poisson + bursts, multi-agent sessions)
bench/profile_backends.py    offline profiling of each backend and collection
bench/check_gpu_release.py   checks whether GPU memory comes back after eviction without gc.collect()
bench/client.py              open-loop replay client
bench/run_all_modes.py       runs strategies × budgets × calibration on/off (× amortization on/off)
bench/evaluate.py            summary table and figures
tests/                       backend agreement tests and router tests
```
