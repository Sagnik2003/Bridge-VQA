"""Generate predictions: python -m bench.run --model bridgevqa --dataset vqav2_val [--limit N].

Writes preds/<model>/<dataset>.jsonl (one line per question). Resumable: shards already present are skipped.
"""
import argparse
import io
import json
import os
import threading
import queue
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image

from bench import data, models

ROOT = os.path.join(os.path.dirname(__file__), "..")


def decode(b):
    return Image.open(io.BytesIO(b)).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["bridgevqa", "blip2"])
    ap.add_argument("--dataset", required=True, choices=list(data.SPECS))
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="stop after N questions (smoke tests); writes *_limitN.jsonl")
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, "preds", args.model)
    os.makedirs(out_dir, exist_ok=True)
    suffix = f"_limit{args.limit}" if args.limit else ""
    out_path = os.path.join(out_dir, f"{args.dataset}{suffix}.jsonl")
    done_shards = set()
    if os.path.exists(out_path) and not args.limit:
        with open(out_path) as f:
            done_shards = {json.loads(l)["shard"] for l in f}
    elif args.limit and os.path.exists(out_path):
        os.remove(out_path)

    model = models.load(args.model)
    pool = ThreadPoolExecutor(16)

    def prep(batch):
        imgs = list(pool.map(decode, [ex["image_bytes"] for ex in batch]))
        return batch, model.pixels(imgs)

    # background producer: read shards + decode/preprocess images while the GPU generates
    q = queue.Queue(maxsize=4)

    def producer():
        n = 0
        for shard, rows in data.shards(args.dataset):
            if shard in done_shards:
                n += len(rows)
                continue
            if args.limit:
                rows = rows[: max(0, args.limit - n)]
            for i in range(0, len(rows), args.bs):
                q.put((shard, *prep(rows[i:i + args.bs]), i + args.bs >= len(rows)))
            n += len(rows)
            if args.limit and n >= args.limit:
                break
        q.put(None)

    threading.Thread(target=producer, daemon=True).start()
    buf, n, t0 = [], 0, time.time()
    with open(out_path, "a") as f:
        while (item := q.get()) is not None:
            shard, batch, pv, last_in_shard = item
            preds = model.predict(pv, [ex["question"] for ex in batch])
            for ex, p in zip(batch, preds):
                buf.append(json.dumps({"shard": shard, "qid": ex["qid"], "question": ex["question"], "pred": p,
                                       "answers": ex.get("answers"), "gt": ex.get("gt"), "cat": ex["cat"]}))
            n += len(batch)
            if last_in_shard:  # flush only complete shards so resume is exact
                f.write("\n".join(buf) + "\n")
                f.flush()
                buf = []
                print(f"[{args.model}/{args.dataset}] {shard} done | {n} q | {n / (time.time() - t0):.1f} q/s", flush=True)
    print(f"finished {out_path}: {n} new questions in {(time.time() - t0) / 60:.1f} min "
          f"| peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
