"""Fetch the evaluation splits (lmms-lab parquet mirrors, images embedded) into benchmarks/data/ (~21 GB)."""
import os

from huggingface_hub import snapshot_download

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

for repo, patterns in [
    ("lmms-lab/VQAv2", ["data/validation-*", "data/testdev-*"]),
    ("lmms-lab/OK-VQA", ["data/*"]),
    ("lmms-lab/textvqa", ["data/validation-*"]),
    ("lmms-lab/VizWiz-VQA", ["data/val-*"]),
    ("lmms-lab/GQA", ["testdev_balanced_*/*"]),
]:
    snapshot_download(repo, repo_type="dataset", allow_patterns=patterns,
                      local_dir=os.path.join(DATA, repo.split("/")[1]), max_workers=8)
    print("done", repo, flush=True)
