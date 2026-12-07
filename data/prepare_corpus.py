import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

parser = argparse.ArgumentParser()
parser.add_argument("--sizes", nargs="*", default=[], help="size-based snapshots, choices: " + ", ".join(config.SNAPSHOT_SIZES))
parser.add_argument("--repos", nargs="*", default=[], help="one collection per repo, choices: " + ", ".join(source["name"] for source in config.SOURCES))
parser.add_argument("--force", action="store_true", help="rebuild snapshots that already exist")
args = parser.parse_args()
if len(args.sizes) == 0 and len(args.repos) == 0:
    args.sizes = ["10mb", "100mb"]

config.RAW_DIR.mkdir(parents=True, exist_ok=True)
config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
source_by_name = {source["name"]: source for source in config.SOURCES}


def collect_text_files(source, extensions):
    repo_dir = config.RAW_DIR / source["name"]
    candidate_files = []
    for file_path in sorted(repo_dir.rglob("*")):
        if not file_path.is_file() or file_path.is_symlink():
            continue
        relative_parts = file_path.relative_to(repo_dir).parts
        if relative_parts[0] == ".git":
            continue
        if file_path.suffix.lower() not in extensions:
            continue
        raw_bytes = file_path.read_bytes()
        if len(raw_bytes) == 0 or len(raw_bytes) > config.MAX_FILE_BYTES:
            continue
        if b"\x00" in raw_bytes:
            continue
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if text.startswith("\ufeff"):
            text = text[1:]
        text = text.replace("\r\n", "\n")
        if text.strip() == "":
            continue
        if not text.endswith("\n"):
            text = text + "\n"
        candidate_files.append({
            "source": source["name"],
            "relative_path": source["name"] + "/" + "/".join(relative_parts),
            "text": text,
            "bytes": len(text.encode("utf-8")),
        })
    return candidate_files


def write_snapshot(snapshot_name, selected_files, manifest_extra):
    snapshot_dir = config.SNAPSHOT_DIR / snapshot_name
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir)
    files_dir = snapshot_dir / "files"
    files_dir.mkdir(parents=True)

    selected_files.sort(key=lambda item: item["path"])

    lines_schema = pa.schema([("file_id", pa.int32()), ("line_no", pa.int32()), ("text", pa.string())])
    lines_writer = pq.ParquetWriter(snapshot_dir / "lines.parquet", lines_schema)
    batch_file_ids = []
    batch_line_numbers = []
    batch_texts = []
    file_rows = []
    total_lines = 0
    total_bytes = 0
    extension_counts = {}
    source_counts = {}
    for file_id, item in enumerate(selected_files):
        output_file = files_dir / item["path"]
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(item["text"], encoding="utf-8", newline="")

        line_list = item["text"].split("\n")[:-1]
        for line_index, line_text in enumerate(line_list):
            batch_file_ids.append(file_id)
            batch_line_numbers.append(line_index + 1)
            batch_texts.append(line_text)
        total_lines += len(line_list)
        total_bytes += item["bytes"]
        file_rows.append({"file_id": file_id, "path": item["path"], "source": item["source"], "bytes": item["bytes"], "n_lines": len(line_list)})

        extension = Path(item["path"]).suffix.lower()
        extension_counts[extension] = extension_counts.get(extension, 0) + 1
        source_counts[item["source"]] = source_counts.get(item["source"], 0) + 1

        if len(batch_texts) >= 500_000:
            lines_writer.write_table(pa.table({"file_id": batch_file_ids, "line_no": batch_line_numbers, "text": batch_texts}, schema=lines_schema))
            batch_file_ids = []
            batch_line_numbers = []
            batch_texts = []
    if len(batch_texts) > 0:
        lines_writer.write_table(pa.table({"file_id": batch_file_ids, "line_no": batch_line_numbers, "text": batch_texts}, schema=lines_schema))
    lines_writer.close()

    files_table = pa.table({
        "file_id": pa.array([row["file_id"] for row in file_rows], pa.int32()),
        "path": [row["path"] for row in file_rows],
        "source": [row["source"] for row in file_rows],
        "bytes": [row["bytes"] for row in file_rows],
        "n_lines": [row["n_lines"] for row in file_rows],
    })
    pq.write_table(files_table, snapshot_dir / "files.parquet")

    manifest = {
        "name": snapshot_name,
        "text_bytes": total_bytes,
        "file_count": len(selected_files),
        "line_count": total_lines,
        **manifest_extra,
        "files_per_source": source_counts,
        "files_per_extension": dict(sorted(extension_counts.items(), key=lambda pair: -pair[1])),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (snapshot_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[snapshot] {snapshot_name}: {len(selected_files)} files, {total_lines} lines, {total_bytes / 2**20:.1f} MiB")


needed_source_names = []
if len(args.sizes) > 0:
    for source in config.SOURCES:
        if source["in_size_snapshots"]:
            needed_source_names.append(source["name"])
for repo_name in args.repos:
    if repo_name not in source_by_name:
        sys.exit(f"unknown repo {repo_name}, choices: {', '.join(source_by_name)}")
    if repo_name not in needed_source_names:
        needed_source_names.append(repo_name)

source_info = {}
for source_name in needed_source_names:
    source = source_by_name[source_name]
    repo_dir = config.RAW_DIR / source["name"]
    if not repo_dir.exists():
        print(f"[clone] {source['url']} @ {source['tag']}")
        subprocess.run(["git", "clone", "--depth", "1", "--branch", source["tag"], source["url"], str(repo_dir)], check=True)
    commit_hash = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    source_info[source_name] = {**source, "commit": commit_hash}
    print(f"[source] {source['name']} commit={commit_hash}")

if len(args.sizes) > 0:
    size_sources = [source_info[name] for name in needed_source_names if source_by_name[name]["in_size_snapshots"]]
    candidate_files = []
    for source in size_sources:
        candidate_files += collect_text_files(source, config.TEXT_EXTENSIONS)
    total_available_bytes = sum(item["bytes"] for item in candidate_files)
    print(f"[filter] {len(candidate_files)} text files available for size-based snapshots, {total_available_bytes / 2**20:.1f} MiB in total")

    for size_name in args.sizes:
        target_bytes = config.SNAPSHOT_SIZES[size_name]
        if (config.SNAPSHOT_DIR / size_name).exists() and not args.force:
            print(f"[skip] {size_name} already exists (use --force to rebuild)")
            continue
        shuffled_files = list(candidate_files)
        random.Random(config.SNAPSHOT_SEED).shuffle(shuffled_files)
        selected_files = []
        selected_bytes = 0
        copy_round = 0
        while selected_bytes < target_bytes:
            for item in shuffled_files:
                if selected_bytes >= target_bytes:
                    break
                if copy_round == 0:
                    output_path = item["relative_path"]
                else:
                    output_path = f"copy{copy_round}/" + item["relative_path"]
                selected_files.append({"path": output_path, "source": item["source"], "text": item["text"], "bytes": item["bytes"]})
                selected_bytes += item["bytes"]
            copy_round += 1
        write_snapshot(size_name, selected_files, {"kind": "size", "target_bytes": target_bytes, "corpus_passes": copy_round,
                                                   "seed": config.SNAPSHOT_SEED, "sources": size_sources})

for repo_name in args.repos:
    snapshot_name = config.REPO_COLLECTION_PREFIX + repo_name
    if (config.SNAPSHOT_DIR / snapshot_name).exists() and not args.force:
        print(f"[skip] {snapshot_name} already exists (use --force to rebuild)")
        continue
    repo_files = collect_text_files(source_info[repo_name], config.TEXT_EXTENSIONS + config.REPO_EXTRA_EXTENSIONS)
    selected_files = []
    for item in repo_files:
        selected_files.append({"path": item["relative_path"], "source": item["source"], "text": item["text"], "bytes": item["bytes"]})
    del repo_files
    write_snapshot(snapshot_name, selected_files, {"kind": "repo", "corpus_passes": 1, "sources": [source_info[repo_name]]})
    del selected_files
