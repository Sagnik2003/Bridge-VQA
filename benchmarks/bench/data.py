"""Uniform shard iterator over the lmms-lab parquet mirrors.

Each shard yields a list of examples: {qid, question, image_bytes, answers (list|None), gt (str|None), cat (str)}.
"""
import glob
import os

import pyarrow.parquet as pq

DATA = os.path.join(os.path.dirname(__file__), "..", "data")

SPECS = {
    # name: (glob, metric)
    "vqav2_val": ("VQAv2/data/validation-*.parquet", "vqa"),
    "vqav2_testdev": ("VQAv2/data/testdev-*.parquet", None),
    "okvqa_val": ("OK-VQA/data/val2014-*.parquet", "vqa"),
    "textvqa_val": ("textvqa/data/validation-*.parquet", "vqa"),
    "vizwiz_val": ("VizWiz-VQA/data/val-*.parquet", "vqa"),
    "gqa_testdev": ("GQA/testdev_balanced_instructions/*.parquet", "em"),
}


def metric_of(name):
    return SPECS[name][1]


def _gqa_images():
    imgs = {}
    for f in glob.glob(os.path.join(DATA, "GQA/testdev_balanced_images/*.parquet")):
        for r in pq.read_table(f).to_pylist():
            imgs[r["id"]] = r["image"]["bytes"]
    return imgs


def _row(name, r, gqa_imgs=None):
    if name.startswith("vqav2"):
        answers = [a["answer"] for a in r["answers"]] if r.get("answers") else None
        return dict(qid=int(r["question_id"]), question=r["question"], image_bytes=r["image"]["bytes"],
                    answers=answers, cat=r.get("answer_type") or "")
    if name == "okvqa_val":
        return dict(qid=int(r["question_id"]), question=r["question"], image_bytes=r["image"]["bytes"],
                    answers=r["answers"], cat=r["question_type"])
    if name == "textvqa_val":
        return dict(qid=int(r["question_id"]), question=r["question"], image_bytes=r["image"]["bytes"],
                    answers=r["answers"], cat="")
    if name == "vizwiz_val":
        return dict(qid=r["question_id"], question=r["question"], image_bytes=r["image"]["bytes"],
                    answers=r["answers"], cat=r["category"] or "")
    if name == "gqa_testdev":
        return dict(qid=r["id"], question=r["question"], image_bytes=gqa_imgs[r["imageId"]],
                    gt=r["answer"], cat=r["types"]["structural"])
    raise KeyError(name)


def shards(name):
    files = sorted(glob.glob(os.path.join(DATA, SPECS[name][0])))
    if not files:
        raise FileNotFoundError(f"no parquet files for {name}")
    gqa_imgs = _gqa_images() if name == "gqa_testdev" else None
    cols = None
    if name == "gqa_testdev":
        cols = ["id", "imageId", "question", "answer", "types"]
    for f in files:
        rows = pq.read_table(f, columns=cols).to_pylist()
        yield os.path.basename(f), [_row(name, r, gqa_imgs) for r in rows]
