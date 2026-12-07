import argparse
import json
import random
import re
import string
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from search import catalog

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True, help="output file name, e.g. calib / eval_rate4")
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--collections", nargs="+", default=["10mb", "100mb"])
parser.add_argument("--duration", type=float, default=60.0, help="length of the request stream in seconds")
parser.add_argument("--rate", type=float, default=4.0, help="average requests per second (Poisson)")
parser.add_argument("--burst-rate", type=float, default=0.05, help="average number of bursts per second")
parser.add_argument("--burst-size", type=int, default=10, help="requests arriving together in one burst")
parser.add_argument("--mix", nargs=3, type=float, default=[0.4, 0.4, 0.2], metavar=("COMMON", "RARE", "NONE"))
parser.add_argument("--k", type=int, default=config.DEFAULT_K)
parser.add_argument("--pool-size", type=int, default=60, help="candidate queries per type per collection")
parser.add_argument("--agents", type=int, default=0, help="number of concurrent agents; 0 = each request picks a collection uniformly")
parser.add_argument("--session-len", type=float, default=5.0, help="average number of queries an agent sends to one repo before switching")
parser.add_argument("--zipf", type=float, default=1.0, help="Zipf exponent of repo popularity; 0 = all repos equally popular")
args = parser.parse_args()

generator = random.Random(args.seed)
previous_collection = None
token_pattern = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")

query_pools = {}
for collection_name in args.collections:
    lines_table = pd.read_parquet(catalog.collection_dir(collection_name) / "lines.parquet", columns=["text"])
    all_lines = lines_table["text"].tolist()
    whole_text = "\n".join(all_lines)

    sampled_lines = generator.sample(all_lines, min(50_000, len(all_lines)))
    token_counter = Counter()
    for line_text in sampled_lines:
        token_counter.update(token_pattern.findall(line_text))
    top_tokens = [token for token, count in token_counter.most_common(200)]
    common_queries = generator.sample(top_tokens, min(args.pool_size, len(top_tokens)))

    rare_queries = []
    attempts = 0
    while len(rare_queries) < args.pool_size and attempts < args.pool_size * 50:
        attempts += 1
        line_text = generator.choice(all_lines)
        if len(line_text) < 12:
            continue
        piece_length = generator.randint(8, min(32, len(line_text)))
        start_position = generator.randint(0, len(line_text) - piece_length)
        piece = line_text[start_position:start_position + piece_length]
        if len(piece.replace(" ", "").replace("\t", "")) < 4:
            continue
        if whole_text.count(piece) > 20:
            continue
        rare_queries.append(piece)

    none_queries = []
    while len(none_queries) < args.pool_size:
        suffix = "".join(generator.choice(string.ascii_lowercase) for _ in range(generator.randint(4, 12)))
        candidate = generator.choice(top_tokens) + "_" + suffix
        if candidate not in whole_text:
            none_queries.append(candidate)

    query_pools[collection_name] = {"common": common_queries, "rare": rare_queries, "none": none_queries}
    print(f"[pool] {collection_name}: common={len(common_queries)} rare={len(rare_queries)} none={len(none_queries)}")

arrival_times = []
current_time = 0.0
while True:
    current_time += generator.expovariate(args.rate)
    if current_time >= args.duration:
        break
    arrival_times.append(current_time)
burst_time = 0.0
while args.burst_rate > 0:
    burst_time += generator.expovariate(args.burst_rate)
    if burst_time >= args.duration:
        break
    for burst_index in range(args.burst_size):
        arrival_times.append(burst_time + burst_index * 0.001)
arrival_times.sort()

popularity_order = list(args.collections)
generator.shuffle(popularity_order)
collection_weights = []
for rank_index in range(len(popularity_order)):
    collection_weights.append(1.0 / ((rank_index + 1) ** args.zipf))
agent_states = []
for agent_index in range(args.agents):
    agent_states.append({"collection": None, "remaining": 0})

query_types = ["common", "rare", "none"]
config.WORKLOAD_DIR.mkdir(parents=True, exist_ok=True)
output_path = config.WORKLOAD_DIR / f"{args.name}.jsonl"
type_counts = Counter()
collection_counts = Counter()
switch_count = 0
with open(output_path, "w") as output_file:
    for request_index, arrival_time in enumerate(arrival_times):
        agent_index = -1
        if args.agents == 0:
            collection_name = generator.choice(args.collections)
        else:
            agent_index = generator.randrange(args.agents)
            agent_state = agent_states[agent_index]
            if agent_state["remaining"] <= 0:
                agent_state["collection"] = generator.choices(popularity_order, weights=collection_weights)[0]
                session_length = 1
                while generator.random() > 1.0 / args.session_len:
                    session_length += 1
                agent_state["remaining"] = session_length
            agent_state["remaining"] -= 1
            collection_name = agent_state["collection"]
        if request_index > 0 and collection_name != previous_collection:
            switch_count += 1
        previous_collection = collection_name
        collection_counts[collection_name] += 1
        query_type = generator.choices(query_types, weights=args.mix)[0]
        query = generator.choice(query_pools[collection_name][query_type])
        type_counts[query_type] += 1
        request = {
            "request_id": request_index,
            "arrival_s": round(arrival_time, 6),
            "collection": collection_name,
            "query": query,
            "query_type": query_type,
            "query_len": len(query),
            "k": args.k,
            "agent": agent_index,
        }
        output_file.write(json.dumps(request, ensure_ascii=False) + "\n")

meta = {"name": args.name, "seed": args.seed, "collections": args.collections, "duration_s": args.duration, "rate": args.rate,
        "burst_rate": args.burst_rate, "burst_size": args.burst_size, "mix": args.mix, "k": args.k,
        "agents": args.agents, "session_len": args.session_len, "zipf": args.zipf,
        "popularity_order": popularity_order if args.agents > 0 else None,
        "requests": len(arrival_times), "query_types": dict(type_counts), "requests_per_collection": dict(collection_counts),
        "collection_switches": switch_count}
(config.WORKLOAD_DIR / f"{args.name}.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
print(f"[workload] {output_path}: {len(arrival_times)} requests, {len(arrival_times) / args.duration:.2f} req/s, query types {dict(type_counts)}")
print(f"[workload] requests per collection {dict(collection_counts)}, collection switches between consecutive requests: {switch_count}")
