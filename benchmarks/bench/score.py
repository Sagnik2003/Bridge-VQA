"""Score prediction files: python -m bench.score [preds/<model>/<dataset>.jsonl ...]  -> results/scores.json"""
import glob
import json
import os
import sys
from collections import defaultdict

from bench import data
from bench.vqa_metric import exact_match, normalize, vqa_accuracy

ROOT = os.path.join(os.path.dirname(__file__), "..")


def score_file(path):
    dataset = os.path.basename(path).split(".jsonl")[0]
    metric = data.metric_of(dataset.split("_limit")[0])
    if metric is None:
        return None
    per_cat, all_s, empty = defaultdict(list), [], 0
    for line in open(path):
        r = json.loads(line)
        r["pred"] = r["pred"].lower()  # as in LAVIS / lmms-eval post-processing; official eval only lowercases sometimes
        s = vqa_accuracy(r["pred"], r["answers"]) if metric == "vqa" else exact_match(r["pred"], r["gt"])
        all_s.append(s)
        per_cat[r["cat"] or "all"].append(s)
        empty += not normalize(r["pred"])
    pct = lambda xs: round(100 * sum(xs) / len(xs), 2)
    return {"n": len(all_s), "metric": metric, "overall": pct(all_s), "empty_preds": empty,
            "by_category": {k: {"n": len(v), "acc": pct(v)} for k, v in sorted(per_cat.items(), key=lambda kv: -len(kv[1]))}}


def main():
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, "preds/*/*.jsonl")))
    results = {}
    for p in paths:
        s = score_file(p)
        if s:
            key = f"{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)[:-6]}"
            results[key] = s
            print(f"{key:45s} n={s['n']:7d}  acc={s['overall']:6.2f}  " +
                  "  ".join(f"{k}={v['acc']}" for k, v in list(s["by_category"].items())[:4]))
    if not sys.argv[1:]:
        os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
        json.dump(results, open(os.path.join(ROOT, "results/scores.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
