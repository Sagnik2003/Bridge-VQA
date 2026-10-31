"""Convert preds/<model>/vqav2_testdev.jsonl into the EvalAI VQAv2 submission format.

python -m bench.export_evalai bridgevqa  ->  results/vqav2_testdev_<model>_evalai.json
"""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")

model = sys.argv[1] if len(sys.argv) > 1 else "bridgevqa"
rows = [json.loads(l) for l in open(os.path.join(ROOT, f"preds/{model}/vqav2_testdev.jsonl"))]
sub = [{"question_id": int(r["qid"]), "answer": r["pred"].lower()} for r in rows]
assert len(sub) == len({s["question_id"] for s in sub}) == 107394, len(sub)
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
out = os.path.join(ROOT, f"results/vqav2_testdev_{model}_evalai.json")
json.dump(sub, open(out, "w"))
print(f"wrote {len(sub)} answers -> {out}")
