# Bridge-VQA Benchmarks

Evaluation of [`Sagnik2003/Bridge-VQA`](https://huggingface.co/Sagnik2003/Bridge-VQA) on VQAv2 (in-domain) and four zero-shot transfer sets, with BLIP-2 OPT-2.7B as a reference model run through the same harness.

## Results

| Benchmark | Split | # Questions | Metric | Bridge-VQA | BLIP-2 OPT-2.7B (zero-shot) |
|---|---|---:|---|---:|---:|
| **VQAv2** | val2014 | 214,354 | VQA acc | **56.88** | 48.81 |
| OK-VQA | val | 5,046 | VQA acc | **31.87** | 29.87 |
| GQA | testdev-balanced | 12,578 | exact match | **34.55** | 32.06 |
| VizWiz | val | 4,319 | VQA acc | 15.46 | **22.23** |
| TextVQA | val | 5,000 | VQA acc | 7.64 | **24.66** |
| VQAv2 | test-dev | 107,394 | VQA acc | submit [`results/vqav2_testdev_bridgevqa_evalai.json`](results/vqav2_testdev_bridgevqa_evalai.json) to EvalAI | — |

### VQAv2 val by answer type

| Answer type | # Questions | Bridge-VQA | BLIP-2 |
|---|---:|---:|---:|
| yes/no | 80,541 | **75.81** | 68.43 |
| number | 28,134 | **40.22** | 17.85 |
| other | 105,679 | **46.88** | 42.10 |
| **overall** | 214,354 | **56.88** | 48.81 |

### Breakdown of the transfer sets

| Set | Category | # Questions | Bridge-VQA | BLIP-2 |
|---|---|---:|---:|---:|
| GQA | verify | 2,252 | 52.31 | **57.82** |
| GQA | logical | 1,803 | 47.31 | **50.58** |
| GQA | compare | 589 | **40.41** | 37.18 |
| GQA | choose | 1,129 | **35.08** | 12.31 |
| GQA | query | 6,805 | **24.70** | 21.45 |
| VizWiz | yes/no | 195 | 65.85 | **67.38** |
| VizWiz | other | 2,691 | 15.46 | **26.41** |
| VizWiz | unanswerable | 1,385 | **8.77** | 8.28 |
| VizWiz | number | 48 | 3.96 | **6.67** |

Per-category numbers for every set, including OK-VQA's knowledge categories, are in [`results/scores.json`](results/scores.json).

### Takeaways

- **In-domain, fine-tuning beats zero-shot by a wide margin:** +8.1 on VQAv2. Most of the gain is on counting (number: 40.2 vs 17.9).
- **Bridge-VQA transfers slightly better on COCO-like reasoning:** OK-VQA +2.0, GQA +2.5. Much of the GQA lead comes from "choose" questions ("is it X or Y?"), where Bridge-VQA picks one of the offered options and BLIP-2 often doesn't (35.1 vs 12.3). On GQA's verify and logical questions, BLIP-2 is stronger.
- **Bridge-VQA falls behind on out-of-domain images and text reading:** TextVQA −17.0, VizWiz −6.8. Two things probably cause this: CLIP ViT-B/32 sees 224 px with a 7×7 patch grid, while BLIP-2 uses EVA ViT-g; and Bridge-VQA's bridge forwards only question-token embeddings (one per CLIP text token) to the LLM, never raw image patches. Image detail that isn't pulled in by the question's cross-attention never reaches Phi-2.
- **Neither model handles unanswerable questions:** both are below 9% on VizWiz "unanswerable".

## How to read these numbers

- **VQAv2 is in-domain for Bridge-VQA.** The model was fine-tuned on VQAv2 train2014 questions. BLIP-2 never saw VQA training data, so on VQAv2 the comparison favours Bridge-VQA. The transfer sets are fair for both models, since neither trained on them.
- **Possible val2014 overlap.** Training used a `--val_csv`, which may have come from val2014. Training ran with `save_strategy="no"`, so the released weights are the final epoch, not a checkpoint chosen on validation. Any effect on the VQAv2 val number should therefore be small.
- **TextVQA and VizWiz are expected to be weak.** CLIP ViT-B/32 at 224 px can't read scene text. VizWiz needs the model to say "unanswerable" (32% of its questions), and VQAv2 training never teaches that.
- **Run-to-run noise is about ±0.2 points.** Phi-2 runs in 4-bit with bf16 compute, so about 4% of low-confidence answers change with batch size.

## Evaluation protocol

**Bridge-VQA** is loaded the way [`train.py`](../train.py) trained it:
- CLIP ViT-B/32 in fp32.
- Phi-2 in 4-bit NF4 with bf16 compute and double quantization, plus the LoRA adapter.
- The bridge runs under bf16 autocast.
- The input is the raw question with no prompt template. Decoding is greedy, with at most 16 new tokens.

Questions are grouped by CLIP token length, so the prefix is never padded and batched outputs match batch-size-1 outputs.

**Hub code fixes.** The original Hub `modeling_bridgevqa.py` differed from training in three ways, measured on the same 3,000 VQAv2 val questions:

| Issue in the original Hub code | Effect | Fix in [`hub/modeling_bridgevqa.py`](../hub/modeling_bridgevqa.py) |
|---|---|---|
| CLIP in fp16, bridge in fp32 | The README Quickstart crashed with a dtype mismatch | Bridge inputs are cast to the bridge dtype; CLIP and the bridge default to fp32 |
| Phi-2 in fp16, unquantized | −0.36 acc; 15% of answers changed | Phi-2 loads in 4-bit NF4 as trained (pass `load_in_4bit=False` on CPU) |
| No padding mask in `generate` | Batched inference: −0.30 acc, 13% of answers changed, empty answers | `key_padding_mask` restored; the prefix mask comes from `clip_attention_mask`, with padding moved to the left |

With the fix, padded batches of 64 score 55.99 against 55.92 for this harness. 3.6% of answers differ, which matches the bf16 noise between batch sizes.

**BLIP-2 OPT-2.7B** (`Salesforce/blip2-opt-2.7b`) is run zero-shot with the paper/LAVIS recipe: the prompt `Question: {q} Short answer:`, beam size 5, length penalty −1, and at most 10 new tokens. On the full VQAv2 val split it scores 48.81, against 50.1 reported in the BLIP-2 paper (which used LAVIS). The 1.3-point gap is in the usual range for the Hugging Face port.

**Scoring** ([`bench/vqa_metric.py`](bench/vqa_metric.py)):
- Answers are normalized with the official VQA evaluation code (punctuation, articles, number words, contractions), ported to Python.
- Accuracy is min(#matching humans / 3, 1), averaged over the 10 leave-one-out subsets of the human answers.
- GQA uses exact match after the same normalization.
- Predictions are lowercased before scoring, as in LAVIS and lmms-eval.

**Data**: lmms-lab parquet mirrors on the Hugging Face Hub, with images embedded:
- `lmms-lab/VQAv2`
- `lmms-lab/OK-VQA`
- `lmms-lab/GQA`
- `lmms-lab/VizWiz-VQA`
- `lmms-lab/textvqa`

## Reproducing

```bash
cd benchmarks
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python download_data.py                      # ~21 GB into data/

# predictions -> preds/<model>/<dataset>.jsonl (resumable per shard)
CUDA_VISIBLE_DEVICES=0 ./run_all.sh bridgevqa vqav2_val okvqa_val textvqa_val vizwiz_val gqa_testdev vqav2_testdev
CUDA_VISIBLE_DEVICES=0 BS=64 ./run_all.sh blip2 vqav2_val okvqa_val textvqa_val vizwiz_val gqa_testdev

.venv/bin/python -m bench.score                        # -> results/scores.json
.venv/bin/python -m bench.export_evalai bridgevqa      # -> results/vqav2_testdev_bridgevqa_evalai.json
```

On one RTX 5000 Ada (32 GB), Bridge-VQA runs at about 105 questions/s. The full VQAv2 val split takes 35 minutes and needs less than 4 GB of VRAM. BLIP-2 with beam search runs at about 20–35 questions/s and peaks at about 15 GB.

| File | Purpose |
|---|---|
| `bench/models.py` | Bridge-VQA (training-faithful) and BLIP-2 wrappers |
| `bench/data.py` | Uniform loader over the parquet splits |
| `bench/run.py` | Batched, resumable prediction runner |
| `bench/vqa_metric.py` | Official VQA accuracy and normalization |
| `bench/score.py` | Per-dataset and per-category scoring |
| `bench/export_evalai.py` | VQAv2 test-dev submission file |
