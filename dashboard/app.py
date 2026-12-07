import json
import sys
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

st.set_page_config(page_title="CPU or GPU for Agent Text Search", layout="wide")
st.title("Choosing CPU or GPU for LLM Agent Text Search")

service_url = st.sidebar.text_input("Search service URL", config.SERVICE_URL)
health = None
try:
    health = httpx.get(service_url + "/health", timeout=3).json()
    st.sidebar.success(f"Service online — GPU mode: {health['gpu_mode']}")
    st.sidebar.write(f"CPU workers: {health['cpu_workers']} × rg threads: {health['rg_threads']}")
    st.sidebar.write(f"Timing table loaded: {health['timing_table_loaded']}")
except Exception as error:
    st.sidebar.error(f"Service not reachable: {error}")
if health is not None and health["gpu_mode"] == "simulated":
    st.warning("GPU backend is SIMULATED with pandas on this machine. Timings are for pipeline testing only, not for the report.")

search_tab, profile_tab, eval_tab, log_tab = st.tabs(["Live search", "Backend profiling", "Evaluation", "Decision log"])

with search_tab:
    if health is None:
        st.info("Start the service first: uvicorn service.app:app --port 8000")
    else:
        input_columns = st.columns([2, 4, 1, 2])
        collection_name = input_columns[0].selectbox("Collection", health["collections"])
        query_text = input_columns[1].text_input("Query (literal, case-sensitive)", "PyObject_GetAttr")
        k_value = input_columns[2].number_input("K", min_value=0, max_value=config.MAX_K, value=config.DEFAULT_K)
        mode_value = input_columns[3].selectbox("Mode", health["modes"], index=health["modes"].index("auto"))
        if st.button("Search", type="primary"):
            response = httpx.post(service_url + "/search", json={"collection": collection_name, "query": query_text,
                                                                 "k": int(k_value), "mode": mode_value, "request_tag": "dashboard"}, timeout=300)
            if response.status_code != 200:
                st.error(response.text)
            else:
                body = response.json()
                metric_columns = st.columns(4)
                metric_columns[0].metric("Backend", body["backend"].upper())
                metric_columns[1].metric("Matching lines", f"{body['total_matches']:,}")
                metric_columns[2].metric("Service time", f"{body['timings']['service_total_s'] * 1000:.1f} ms")
                if body["predicted_total_s"] is not None:
                    metric_columns[3].metric("Predicted", f"{body['predicted_total_s'] * 1000:.1f} ms")
                st.write("**Reason:** " + body["reason"])
                timing_table = pd.DataFrame({"stage": ["queue wait", "evict", "load", "search", "result handling"],
                                             "ms": [body["timings"]["queue_wait_s"] * 1000, body["timings"]["evict_s"] * 1000, body["timings"]["load_s"] * 1000,
                                                    body["timings"]["search_s"] * 1000, body["timings"]["result_s"] * 1000]})
                st.bar_chart(timing_table, x="stage", y="ms", horizontal=True)
                st.dataframe(pd.DataFrame(body["results"]), width="stretch", hide_index=True)
        st.subheader("Current service state")
        service_state = httpx.get(service_url + "/state", timeout=5).json()
        state_columns = st.columns(3)
        state_columns[0].metric("VRAM budget", f"{service_state['gpu_vram_budget_bytes'] / 2**20:,.0f} MiB")
        state_columns[1].metric("VRAM used by cache", f"{service_state['gpu_cache_used_bytes'] / 2**20:,.0f} MiB")
        state_columns[2].metric("GPU exec correction", f"{service_state['queues']['calib']['gpu_exec'] * 1000:.2f} ms")
        st.write("**Collections in GPU cache (least recently used first):** " + ", ".join(entry["collection"] for entry in service_state["gpu_cache"]))
        st.json(service_state)

with profile_tab:
    if not config.PROFILE_CSV.exists():
        st.info("No profiling data yet. Run: python bench/profile_backends.py")
    else:
        profile = pd.read_csv(config.PROFILE_CSV)
        profile["exec_ms"] = (profile["search_s"] + profile["result_s"]) * 1000
        profile["strategy"] = profile["backend"] + " / " + profile["cache_state"]
        st.caption(f"GPU mode during profiling: {profile['gpu_mode'].iloc[0]}  ·  {len(profile):,} measurements")

        st.subheader("Median search + result time (ms) by collection")
        exec_pivot = profile.groupby(["collection", "strategy"])["exec_ms"].median().unstack("strategy")
        st.bar_chart(exec_pivot, stack=False)

        st.subheader("Median search + result time (ms) by query type")
        type_pivot = profile.groupby(["query_type", "strategy"])["exec_ms"].median().unstack("strategy")
        st.bar_chart(type_pivot, stack=False)

        st.subheader("GPU load time (ms) per collection")
        reload_rows = profile[profile["cache_state"] == "reload"]
        if len(reload_rows) > 0:
            st.bar_chart(reload_rows.groupby("collection")["load_s"].median() * 1000)

        st.subheader("Stage breakdown (median ms)")
        stage_table = profile.groupby(["collection", "strategy"])[["load_s", "search_s", "result_s"]].median() * 1000
        st.dataframe(stage_table.round(2), width="stretch")

        memory_file = config.PROFILE_CSV.parent / "profile_memory.json"
        if memory_file.exists():
            st.subheader("Memory")
            st.json(json.loads(memory_file.read_text()))
        if config.TIMING_TABLE_JSON.exists():
            with st.expander("Timing lookup table"):
                st.json(json.loads(config.TIMING_TABLE_JSON.read_text()))

with eval_tab:
    summary_path = config.EVAL_DIR / "summary.csv"
    if not summary_path.exists():
        st.info("No evaluation yet. Run bench/run_all_modes.py then bench/evaluate.py")
    else:
        summary = pd.read_csv(summary_path)
        scenario_name = st.selectbox("Scenario", sorted(summary["scenario"].unique()))
        scenario_rows = summary[summary["scenario"] == scenario_name]
        st.dataframe(scenario_rows.drop(columns=["scenario"]).round(3), width="stretch", hide_index=True)
        st.subheader("P50 / P95 end-to-end latency (ms)")
        st.bar_chart(scenario_rows.set_index("label")[["p50_ms", "p95_ms"]], stack=False)

        st.subheader("Latency CDF")
        cdf_lines = {}
        for run_file in sorted((config.EVAL_DIR / "runs").glob(f"{scenario_name}__*.csv")):
            run_table = pd.read_csv(run_file)
            latencies_ms = run_table.loc[run_table["status"] == 200, "end_to_end_s"].sort_values().reset_index(drop=True) * 1000
            quantile_points = [index / 100 for index in range(1, 100)]
            cdf_lines[run_file.stem.split("__")[-1]] = [latencies_ms.quantile(point) for point in quantile_points]
        if len(cdf_lines) > 0:
            cdf_table = pd.DataFrame(cdf_lines, index=[index for index in range(1, 100)])
            cdf_table.index.name = "percentile"
            st.line_chart(cdf_table)

with log_tab:
    if not config.DECISION_LOG.exists():
        st.info("No decisions logged yet.")
    else:
        log_lines = config.DECISION_LOG.read_text().strip().split("\n")
        recent_entries = [json.loads(line) for line in log_lines[-500:]]
        log_table = pd.DataFrame(recent_entries)
        log_table["service_ms"] = log_table["service_total_s"] * 1000
        log_table["predicted_ms"] = log_table["predicted_total_s"] * 1000
        backend_counts = log_table.groupby(["mode", "backend"]).size().unstack("backend").fillna(0)
        st.subheader("Backend choices by mode (last 500 requests)")
        st.bar_chart(backend_counts)
        st.subheader("Recent decisions")
        st.dataframe(log_table[["time", "mode", "collection", "query", "backend", "reason", "total_matches", "predicted_ms", "service_ms"]].iloc[::-1].round(2),
                     width="stretch", hide_index=True)
