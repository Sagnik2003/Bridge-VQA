# Bridge-VQA: Multimodal Visual Question Answering with Dual-Attention Bridge & Quantized LLM

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Sagnik2003%2FBridge--VQA-yellow)](https://huggingface.co/Sagnik2003/Bridge-VQA)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)

**Bridge-VQA** is a lightweight, high-performance open-source Multimodal Visual Question Answering (VQA) framework. It bridges a frozen **CLIP** visual-text encoder with a 4-bit quantized **Phi-2** Large Language Model using a custom **Dual-Attention Residual Bridge Network** (Cross-Attention + Self-Attention with residual skip connections) and Parameter-Efficient Fine-Tuning (PEFT LoRA).

The model weights are uploaded and directly accessible on Hugging Face Hub at [`Sagnik2003/Bridge-VQA`](https://huggingface.co/Sagnik2003/Bridge-VQA).

---

## 🌟 Key Features

- **Dual-Attention Residual Bridge**: Questions attend to image feature patches via Cross-Attention, followed by Self-Attention over fused multimodal embeddings with residual skip connections (`queries + cross_attn` and `fused1 + self_attn`) to preserve signal fidelity.
- **Efficient Fine-Tuning**: Keeps heavy backbone weights (CLIP & 4-bit Phi-2) frozen while training only lightweight bridge layers and low-rank adapter deltas (LoRA).
- **Hugging Face Native**: Seamless integration with `AutoModel.from_pretrained("Sagnik2003/Bridge-VQA", trust_remote_code=True)`.
- **Threaded DataLoader & Trainer**: Built-in Windows-safe multithreaded prefetching and custom parameter saving routines to prevent worker deadlocks and disk bloat.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    subgraph Input ["Multimodal Input"]
        I["Image (224x224)"]
        Q["Question Text"]
    end

    subgraph Encoders ["Frozen Backbones"]
        V["CLIP Vision Model"]
        T["CLIP Text Model"]
    end

    subgraph Bridge ["Trainable Dual-Attention Bridge with Residual Connections"]
        Proj["Linear Text Projection (512 -> 768)"]
        
        subgraph Block1 ["Cross-Attention Block"]
            Cross["Cross-Attention\n(Query: Text, Key/Value: Image)"]
            Add1(("+ Residual 1"))
            Norm1["LayerNorm 1"]
        end
        
        subgraph Block2 ["Self-Attention Block"]
            Self["Self-Attention\n(Fused Tokens + Mask)"]
            Add2(("+ Residual 2"))
            Norm2["LayerNorm 2"]
        end
        
        Fusion["Linear Fusion Projection (768 -> 2560)"]
        Norm3["LayerNorm 3"]
    end

    subgraph LLM ["Quantized Language Model"]
        Phi2["Phi-2 2.7B LLM (4-bit NF4 + PEFT LoRA)"]
    end

    subgraph Output ["Answer Generation"]
        A["Predicted Answer"]
    end

    I --> V
    Q --> T
    T --> Proj
    
    V -->|"Key / Value"| Cross
    Proj -->|"Query"| Cross
    
    Proj -->|"Skip (Residual)"| Add1
    Cross --> Add1
    Add1 --> Norm1
    
    Norm1 --> Self
    Norm1 -->|"Skip (Residual)"| Add2
    Self --> Add2
    Add2 --> Norm2
    
    Norm2 --> Fusion
    Fusion --> Norm3
    Norm3 -->|"Multimodal Prefix Embeddings"| Phi2
    Phi2 --> A
```

---

## 📊 Benchmark Results

Bridge-VQA was evaluated on VQAv2 (in-domain) and four zero-shot transfer sets. BLIP-2 OPT-2.7B, a similar frozen-encoder → bridge → frozen-2.7B-LLM design, ran zero-shot through the same harness as a reference. Each score covers the full split.

| Benchmark | Split | # Questions | Metric | Bridge-VQA | BLIP-2 OPT-2.7B (zero-shot) |
|---|---|---:|---|---:|---:|
| **VQAv2** | val2014 | 214,354 | VQA acc | **56.88** | 48.81 |
| OK-VQA | val | 5,046 | VQA acc | **31.87** | 29.87 |
| GQA | testdev-balanced | 12,578 | exact match | **34.55** | 32.06 |
| VizWiz | val | 4,319 | VQA acc | 15.46 | **22.23** |
| TextVQA | val | 5,000 | VQA acc | 7.64 | **24.66** |

**VQAv2 val by answer type**

| Answer type | # Questions | Bridge-VQA | BLIP-2 OPT-2.7B |
|---|---:|---:|---:|
| yes/no | 80,541 | **75.81** | 68.43 |
| number | 28,134 | **40.22** | 17.85 |
| other | 105,679 | **46.88** | 42.10 |
| **overall** | 214,354 | **56.88** | 48.81 |

BLIP-2 runs zero-shot, while Bridge-VQA was fine-tuned on VQAv2. Full details are in [`benchmarks/README.md`](benchmarks/README.md).

---

## 🚀 Quickstart & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Sagnik2003/Bridge-VQA.git
cd Bridge-VQA
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 💡 How to Use (Hugging Face Hub)

You can run predictions directly using model weights hosted on Hugging Face:

```python
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer, CLIPImageProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Load Bridge-VQA directly from Hugging Face
model = AutoModel.from_pretrained("Sagnik2003/Bridge-VQA", trust_remote_code=True).to(device)
model.eval()

# 2. Load Processors & Tokenizers
tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2", trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

image_processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")

# 3. Prepare Input Image & Question
img = Image.open("sample.jpg").convert("RGB")
question = "What color is the car in the image?"

pixel_values = image_processor(images=img, return_tensors="pt")["pixel_values"].to(device)
clip_text = clip_tokenizer([question], return_tensors="pt", padding=True).to(device)

# 4. Generate Prediction
output_ids = model.generate(
    pixel_values=pixel_values,
    clip_input_ids=clip_text["input_ids"],
    clip_attention_mask=clip_text["attention_mask"],
    tokenizer=tokenizer,
    max_new_tokens=20,
)

prediction = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
print(f"Question:   {question}")
print(f"Prediction: {prediction}")
```

---

## 💻 Running Command-Line Inference

Use `inference.py` to test individual images:

```bash
python inference.py \
  --model_id "Sagnik2003/Bridge-VQA" \
  --image_path "path/to/image.jpg" \
  --question "How many objects are visible?" \
  --max_new_tokens 20
```

---

## 🏋️ Training the Pipeline

### 1. Dataset Layout
Organize your VQA dataset into a CSV file containing `image_name`, `question`, and `answer`:

```csv
image_name,question,answer
COCO_train2014_000000000025.jpg,What is on the table?,a plate of food
COCO_train2014_000000000030.jpg,Is it daytime or nighttime?,daytime
```

### 2. Execute Training
Run `train.py` with your dataset paths:

```bash
python train.py \
  --train_csv "path/to/vqa_train.csv" \
  --train_img_dir "path/to/train_images" \
  --val_csv "path/to/vqa_val.csv" \
  --val_img_dir "path/to/val_images" \
  --epochs 4 \
  --batch_size 32 \
  --lr_bridge 1e-4 \
  --lr_lora 2e-5 \
  --save_dir "./bridge-vqa-final"
```

---

## 📁 Repository Structure

```
Bridge-VQA/
├── README.md                 # Professional repository documentation
├── requirements.txt          # Minimal Python dependencies
├── .gitignore                # Weight, dataset, and cache exclusion rules
├── train.py                  # CLI script for fine-tuning Bridge-VQA
├── inference.py              # CLI script for single-sample inference
├── hub/
│   └── modeling_bridgevqa.py # Remote code published to the Hugging Face Hub (AutoModel)
├── src/
│   ├── __init__.py           # Package exports
│   ├── dataset.py            # Data loading, pixel prefetching, and collator
│   └── utils.py              # ThreadedDataLoader & custom parameter saver
└── benchmarks/               # VQAv2 / OK-VQA / GQA / VizWiz / TextVQA evaluation harness & results
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Acknowledgments & Citation

- **Base Vision Backbone**: [OpenAI CLIP](https://huggingface.co/openai/clip-vit-base-patch32)
- **Base LLM Backbone**: [Microsoft Phi-2](https://huggingface.co/microsoft/phi-2)
- **Model Card**: [`Sagnik2003/Bridge-VQA`](https://huggingface.co/Sagnik2003/Bridge-VQA)
