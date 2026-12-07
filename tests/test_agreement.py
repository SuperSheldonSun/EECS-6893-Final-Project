import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from search import catalog
from search.cpu_backend import search_cpu
from search.gpu_backend import search_gpu, unload_collection
from search.reference import search_reference

TINY_FILES = {
    "a/alpha.py": "def foo():\n    return foo_bar  # foo\n\nfoo\nx: foo: y\n",
    "a/beta.md": "# Title\nnothing here\nFoo is not foo? yes foo\n",
    "b/gamma.rs": "fn main() {\n    println!(\"--flag value\");\n}\n",
    "b/中文.txt": "你好，世界\n世界和平\n",
    ".hidden/delta.yml": "key: foo\n-e: dash\n",
    "c/eps.txt": "\tindent foo\ntrailing space foo \n",
}

TINY_QUERIES = ["foo", "Foo", "foo:", ": ", "世界", "--flag", "-e", "nothing", "zzz_absent", " ", "fn main() {", "o"]


@pytest.fixture(scope="module")
def tiny_snapshot(tmp_path_factory):
    snapshot_root = tmp_path_factory.mktemp("snapshots")
    collection_folder = snapshot_root / "tiny"
    files_folder = collection_folder / "files"
    sorted_paths = sorted(TINY_FILES)
    file_ids = []
    line_numbers = []
    texts = []
    for file_id, relative_path in enumerate(sorted_paths):
        output_file = files_folder / relative_path
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(TINY_FILES[relative_path], encoding="utf-8", newline="")
        line_list = TINY_FILES[relative_path].split("\n")[:-1]
        for line_index, line_text in enumerate(line_list):
            file_ids.append(file_id)
            line_numbers.append(line_index + 1)
            texts.append(line_text)
    lines_schema = pa.schema([("file_id", pa.int32()), ("line_no", pa.int32()), ("text", pa.string())])
    pq.write_table(pa.table({"file_id": file_ids, "line_no": line_numbers, "text": texts}, schema=lines_schema), collection_folder / "lines.parquet")
    pq.write_table(pa.table({
        "file_id": pa.array(list(range(len(sorted_paths))), pa.int32()),
        "path": sorted_paths,
        "source": ["tiny"] * len(sorted_paths),
        "bytes": [len(TINY_FILES[p].encode()) for p in sorted_paths],
        "n_lines": [len(TINY_FILES[p].split("\n")) - 1 for p in sorted_paths],
    }), collection_folder / "files.parquet")
    (collection_folder / "manifest.json").write_text(json.dumps({"name": "tiny", "text_bytes": sum(len(v.encode()) for v in TINY_FILES.values())}))
    return snapshot_root


def compare_backends(collection_name, query, k, snapshot_dir):
    expected = search_reference(collection_name, query, k, snapshot_dir)
    cpu_answer = search_cpu(collection_name, query, k, snapshot_dir=snapshot_dir)
    gpu_resident_answer = search_gpu(collection_name, query, k, reload=False, snapshot_dir=snapshot_dir)
    gpu_reload_answer = search_gpu(collection_name, query, k, reload=True, snapshot_dir=snapshot_dir)
    for name, answer in [("cpu", cpu_answer), ("gpu_resident", gpu_resident_answer), ("gpu_reload", gpu_reload_answer)]:
        assert answer["total_matches"] == expected["total_matches"], f"{name} total differs, query={query!r}"
        assert answer["results"] == expected["results"], f"{name} first K results differ, query={query!r}"


@pytest.mark.parametrize("query", TINY_QUERIES)
@pytest.mark.parametrize("k", [1, 3, 100])
def test_tiny_collection(tiny_snapshot, query, k):
    compare_backends("tiny", query, k, tiny_snapshot)
    unload_collection()


@pytest.mark.skipif("10mb" not in catalog.list_collections(), reason="10mb snapshot has not been built yet")
@pytest.mark.parametrize("query", ["self", "return None", "PyObject *", "zz_no_such_text_zz", "fn ", "import", "Copyright (c)"])
def test_real_10mb(query):
    compare_backends("10mb", query, config.DEFAULT_K, None)
