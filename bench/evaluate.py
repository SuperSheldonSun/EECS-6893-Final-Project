import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

MODE_ORDER = ["cpu", "gpu_reload", "gpu", "size", "auto", "auto-nocalib", "auto-greedy"]
MODE_LABELS = {"cpu": "1. CPU only", "gpu_reload": "2. GPU reload", "gpu": "3. GPU resident", "size": "4. Size routing",
               "auto": "5. Our policy", "auto-nocalib": "5b. Our policy (no online calib)",
               "auto-greedy": "5c. Our policy (no amortization / eviction penalty)"}
STAGE_COLUMNS = ["queue_wait_s", "evict_s", "load_s", "search_s", "result_s", "overhead_s"]
STAGE_NAMES = {"queue_wait_s": "queue wait", "evict_s": "evict", "load_s": "load", "search_s": "search",
               "result_s": "result handling", "overhead_s": "worker overhead"}


def parse_run_name(run_name):
    name_parts = run_name.split("__")
    variant = name_parts[-1]
    scenario = "__".join(name_parts[:-1])
    budget_label = "unl"
    for part in name_parts:
        if part.startswith("b") and (part[1:].isdigit() or part[1:] in ("unl", "any")):
            budget_label = part[1:]
    return scenario, variant, name_parts[0], budget_label


def median_relative_error(predicted, actual):
    return float(((predicted - actual).abs() / actual).median())


def save_figure(figure, file_name):
    figure.tight_layout()
    figure.savefig(figure_dir / file_name, dpi=150)
    plt.close(figure)


run_files = sorted((config.EVAL_DIR / "runs").glob("*.csv"))
if len(run_files) == 0:
    print("No evaluation results found. Run bench/run_all_modes.py first.")
    sys.exit(1)

all_runs = []
for run_file in run_files:
    run_table = pd.read_csv(run_file)
    scenario, variant, workload_label, budget_label = parse_run_name(run_file.stem)
    run_table["scenario"] = scenario
    run_table["variant"] = variant
    run_table["workload_label"] = workload_label
    run_table["budget_label"] = budget_label
    for column in STAGE_COLUMNS + ["pred_exec_s", "pred_raw_exec_s", "calib_gpu_exec_s", "evicted"]:
        if column not in run_table.columns:
            run_table[column] = float("nan")
    all_runs.append(run_table)

runs = pd.concat(all_runs, ignore_index=True)
runs["finish_s"] = runs["sent_at_s"] + runs["end_to_end_s"]
runs["evict_s"] = runs["evict_s"].fillna(0.0)
runs["overhead_s"] = runs["overhead_s"].fillna(0.0)
runs["exec_s"] = runs["search_s"] + runs["result_s"] + runs["overhead_s"]
ok_runs = runs[runs["status"] == 200]


def ok_rows_for(scenario, variant):
    return ok_runs[(ok_runs["scenario"] == scenario) & (ok_runs["variant"] == variant)]


summary_rows = []
for (scenario, variant), group in runs.groupby(["scenario", "variant"]):
    ok_rows = group[group["status"] == 200]
    makespan = ok_rows["finish_s"].max() - ok_rows["sent_at_s"].min()

    predicted_rows = ok_rows[ok_rows["predicted_total_s"].notna() & (ok_rows["service_total_s"] > 0)]
    median_abs_error_ms = float("nan")
    median_rel_error = float("nan")
    if len(predicted_rows) > 0:
        absolute_error = (predicted_rows["predicted_total_s"] - predicted_rows["service_total_s"]).abs()
        median_abs_error_ms = float(absolute_error.median() * 1000)
        median_rel_error = float((absolute_error / predicted_rows["service_total_s"]).median())

    exec_error = {}
    for backend in ["gpu", "cpu"]:
        backend_rows = ok_rows[(ok_rows["backend"] == backend) & ok_rows["pred_exec_s"].notna() & (ok_rows["exec_s"] > 0)]
        if len(backend_rows) > 0:
            exec_error[backend] = median_relative_error(backend_rows["pred_exec_s"], backend_rows["exec_s"])
        else:
            exec_error[backend] = float("nan")

    eviction_count = int((ok_rows["evict_s"] > 0).sum())
    load_count = int((ok_rows["load_s"] > 0).sum())
    duration_minutes = makespan / 60 if makespan > 0 else float("nan")
    summary_rows.append({
        "scenario": scenario,
        "variant": variant,
        "label": MODE_LABELS.get(variant, variant),
        "workload_label": group["workload_label"].iloc[0],
        "budget_label": group["budget_label"].iloc[0],
        "requests": len(group),
        "errors": int((group["status"] != 200).sum()),
        "throughput_qps": len(ok_rows) / makespan if makespan > 0 else float("nan"),
        "p50_ms": ok_rows["end_to_end_s"].quantile(0.50) * 1000,
        "p95_ms": ok_rows["end_to_end_s"].quantile(0.95) * 1000,
        "p99_ms": ok_rows["end_to_end_s"].quantile(0.99) * 1000,
        "mean_ms": ok_rows["end_to_end_s"].mean() * 1000,
        "gpu_share": (ok_rows["backend"] == "gpu").mean(),
        "mean_queue_wait_ms": ok_rows["queue_wait_s"].mean() * 1000,
        "mean_evict_ms": ok_rows["evict_s"].mean() * 1000,
        "mean_load_ms": ok_rows["load_s"].mean() * 1000,
        "mean_search_ms": ok_rows["search_s"].mean() * 1000,
        "mean_result_ms": ok_rows["result_s"].mean() * 1000,
        "mean_overhead_ms": ok_rows["overhead_s"].mean() * 1000,
        "loads": load_count,
        "evictions": eviction_count,
        "evictions_per_min": eviction_count / duration_minutes if duration_minutes > 0 else float("nan"),
        "total_load_s": ok_rows["load_s"].sum(),
        "pred_median_abs_err_ms": median_abs_error_ms,
        "pred_median_rel_err": median_rel_error,
        "gpu_exec_pred_rel_err": exec_error["gpu"],
        "cpu_exec_pred_rel_err": exec_error["cpu"],
        "gpu_mode": str(ok_rows["gpu_mode"].iloc[0]) if len(ok_rows) > 0 else "",
    })

summary = pd.DataFrame(summary_rows)
summary["mode_rank"] = [MODE_ORDER.index(variant) if variant in MODE_ORDER else 99 for variant in summary["variant"]]
summary = summary.sort_values(["scenario", "mode_rank"]).drop(columns=["mode_rank"])
config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
summary.to_csv(config.EVAL_DIR / "summary.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
print(summary[["scenario", "label", "requests", "errors", "throughput_qps", "p50_ms", "p95_ms", "p99_ms", "gpu_share",
               "mean_queue_wait_ms", "evictions", "gpu_exec_pred_rel_err"]].round(3).to_string(index=False))
if (summary["gpu_mode"] == "simulated").any():
    print("\nNote: the GPU was simulated with pandas. These numbers only check the pipeline and must not be reported.")

figure_dir = config.EVAL_DIR / "figures"
figure_dir.mkdir(parents=True, exist_ok=True)

for scenario, group in summary.groupby("scenario", sort=False):
    positions = list(range(len(group)))
    labels = list(group["label"])
    variants = list(group["variant"])

    figure, axis = plt.subplots(figsize=(8, 4))
    bar_width = 0.38
    axis.bar([position - bar_width / 2 for position in positions], group["p50_ms"], width=bar_width, label="P50")
    axis.bar([position + bar_width / 2 for position in positions], group["p95_ms"], width=bar_width, label="P95")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=15)
    axis.set_ylabel("End-to-end latency (ms)")
    axis.set_title(f"Latency by strategy — {scenario}")
    axis.legend()
    save_figure(figure, f"latency_{scenario}.png")

    figure, axis = plt.subplots(figsize=(8, 4))
    bottoms = [0.0] * len(group)
    for stage_column, stage_name in STAGE_NAMES.items():
        heights = [ok_rows_for(scenario, variant)[stage_column].fillna(0.0).mean() * 1000 for variant in variants]
        axis.bar(positions, heights, bottom=bottoms, label=stage_name)
        bottoms = [bottom + height for bottom, height in zip(bottoms, heights)]
    other_heights = []
    for index, variant in enumerate(variants):
        mean_latency_ms = ok_rows_for(scenario, variant)["end_to_end_s"].mean() * 1000
        other_heights.append(max(0.0, mean_latency_ms - bottoms[index]))
    axis.bar(positions, other_heights, bottom=bottoms, label="other (HTTP / framework)")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=15)
    axis.set_ylabel("Mean latency per request (ms)")
    axis.set_title(f"Latency breakdown — {scenario}")
    axis.legend(fontsize=8)
    save_figure(figure, f"breakdown_{scenario}.png")

    figure, axis = plt.subplots(figsize=(8, 4))
    for variant, label in zip(variants, labels):
        latencies_ms = ok_rows_for(scenario, variant)["end_to_end_s"].sort_values() * 1000
        fractions = [(index + 1) / len(latencies_ms) for index in range(len(latencies_ms))]
        axis.plot(latencies_ms, fractions, label=label)
    axis.set_xscale("log")
    axis.set_xlabel("End-to-end latency (ms, log scale)")
    axis.set_ylabel("Fraction of requests")
    axis.set_title(f"Latency CDF — {scenario}")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(fontsize=8)
    save_figure(figure, f"cdf_{scenario}.png")

sweep_rows = summary[summary["budget_label"] != "unl"].copy()
sweep_rows["sweep_group"] = [re.sub(r"_s\d+$", "", label) for label in sweep_rows["workload_label"]]
sweep_rows["preload"] = [scenario.split("__")[1] if len(scenario.split("__")) > 1 else "" for scenario in sweep_rows["scenario"]]
for (sweep_group, preload), group in sweep_rows.groupby(["sweep_group", "preload"]):
    numeric_rows = group[group["budget_label"] != "any"].copy()
    if len(numeric_rows["budget_label"].unique()) < 2:
        continue
    numeric_rows["budget_mib"] = numeric_rows["budget_label"].astype(int)

    figure, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    for variant in MODE_ORDER:
        variant_rows = numeric_rows[numeric_rows["variant"] == variant]
        if len(variant_rows) == 0:
            continue
        label = MODE_LABELS.get(variant, variant)
        by_budget = variant_rows.groupby("budget_mib").agg(p95_mean=("p95_ms", "mean"), p95_std=("p95_ms", "std"),
                                                           gpu_share=("gpu_share", "mean"),
                                                           evictions_per_min=("evictions_per_min", "mean")).reset_index()
        axes[0].errorbar(by_budget["budget_mib"], by_budget["p95_mean"], yerr=by_budget["p95_std"].fillna(0.0), marker="o", capsize=3, label=label)
        axes[1].plot(by_budget["budget_mib"], by_budget["gpu_share"], marker="o", label=label)
        axes[2].plot(by_budget["budget_mib"], by_budget["evictions_per_min"], marker="o", label=label)

    any_rows = group[group["budget_label"] == "any"]
    for variant in MODE_ORDER:
        variant_rows = any_rows[any_rows["variant"] == variant]
        if len(variant_rows) > 0:
            axes[0].axhline(variant_rows["p95_ms"].mean(), linestyle="--", color="gray" if variant == "cpu" else "black",
                            label=MODE_LABELS.get(variant, variant) + " (budget-independent)")

    axes[0].set_yscale("log")
    axes[0].set_ylabel("P95 latency (ms, log)")
    axes[0].set_title(f"VRAM budget sweep — {sweep_group} ({preload})")
    axes[0].legend(fontsize=7)
    axes[1].set_ylabel("Share of requests on GPU")
    axes[2].set_ylabel("Evictions per minute")
    axes[2].set_xlabel("VRAM budget for the search service (MiB)")
    for axis in axes:
        axis.grid(True, alpha=0.3)
    save_figure(figure, f"sweep_{sweep_group}__{preload}.png")

for scenario in runs["scenario"].unique():
    scenario_runs = ok_runs[ok_runs["scenario"] == scenario]
    variants_here = set(scenario_runs["variant"])
    if "auto" not in variants_here or "auto-nocalib" not in variants_here:
        continue

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    box_data = []
    box_labels = []
    for variant in ["auto-nocalib", "auto"]:
        gpu_rows = scenario_runs[(scenario_runs["variant"] == variant) & (scenario_runs["backend"] == "gpu") & (scenario_runs["exec_s"] > 0)]
        relative_error = ((gpu_rows["pred_exec_s"] - gpu_rows["exec_s"]).abs() / gpu_rows["exec_s"]).dropna()
        box_data.append(relative_error * 100)
        box_labels.append(MODE_LABELS[variant])
    axes[0].boxplot(box_data, showfliers=False)
    axes[0].set_xticks([1, 2])
    axes[0].set_xticklabels(box_labels, fontsize=8)
    axes[0].set_ylabel("GPU exec-time prediction error (%)")
    axes[0].set_title("Prediction error, GPU-routed requests")

    auto_rows = scenario_runs[scenario_runs["variant"] == "auto"].sort_values("sent_at_s")
    axes[1].plot(auto_rows["sent_at_s"], auto_rows["calib_gpu_exec_s"] * 1000, label="GPU exec correction")
    axes[1].plot(auto_rows["sent_at_s"], auto_rows["calib_cpu_exec_s"] * 1000, label="CPU exec correction")
    axes[1].set_xlabel("Time since start (s)")
    axes[1].set_ylabel("Online correction (ms)")
    axes[1].set_title("Online calibration over time")
    axes[1].legend(fontsize=8)
    figure.suptitle(scenario)
    save_figure(figure, f"calib_{scenario}.png")

for scenario in runs["scenario"].unique():
    if "repos" not in scenario and "mixed" not in scenario:
        continue
    auto_rows = ok_rows_for(scenario, "auto")
    if len(auto_rows) == 0:
        continue

    figure, axis = plt.subplots(figsize=(10, 4))
    for backend, color in [("cpu", "tab:blue"), ("gpu", "tab:orange")]:
        backend_rows = auto_rows[auto_rows["backend"] == backend]
        axis.scatter(backend_rows["sent_at_s"], backend_rows["end_to_end_s"] * 1000, s=8, color=color, label=backend.upper())
    for sent_at in auto_rows[auto_rows["evict_s"] > 0]["sent_at_s"]:
        axis.axvline(sent_at, color="red", alpha=0.15, linewidth=1)
    axis.set_yscale("log")
    axis.set_xlabel("Time since start (s)  ·  red lines = GPU evictions")
    axis.set_ylabel("End-to-end latency (ms, log)")
    axis.set_title(f"Routing timeline (our policy) — {scenario}")
    axis.legend()
    save_figure(figure, f"timeline_{scenario}.png")

print(f"\n[evaluate] wrote {config.EVAL_DIR / 'summary.csv'} and {figure_dir}/")
