import os
import pathlib
import torch
from typing import List, Dict, Any, Optional
from PIL import Image as PILImage
from datasets import load_dataset


def load_pixels(img_path: str, clip_processor: Optional[Any] = None) -> torch.Tensor:
    """
    Load pre-cached CLIP pixel tensor (.pt) located alongside the image file.
    Falls back to on-the-fly PIL loading + CLIP image processor if .pt does not exist.

    Args:
        img_path (str): Absolute or relative path to the image file.
        clip_processor: CLIPProcessor instance used for fallback processing.

    Returns:
        torch.Tensor: Float tensor of shape (3, 224, 224).
    """
    pt_path = pathlib.Path(img_path).with_suffix(".pt")
    if pt_path.exists():
        return torch.load(pt_path, weights_only=True).float()

    # Fallback to PIL loading
    img = PILImage.open(img_path).convert("RGB")
    if clip_processor is not None:
        return clip_processor.image_processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
    else:
        raise ValueError(
            f"Pre-cached tensor not found at {pt_path} and clip_processor was not provided for fallback processing."
        )


def load_vqa_dataset(csv_path: str, image_dir: str):
    """
    Load VQA dataset from CSV file and prefix image paths with image_dir.

    Args:
        csv_path (str): Path to CSV containing 'image_name', 'question', 'answer'.
        image_dir (str): Path to directory containing the images.

    Returns:
        Dataset: Hugging Face dataset instance with resolved image paths.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset CSV file not found: {csv_path}")

    raw_ds = load_dataset("csv", data_files=csv_path, split="train")

    def _append_image_path(example):
        example["image_name"] = os.path.join(image_dir, example["image_name"])
        return example

    return raw_ds.map(_append_image_path)


class VQADataCollator:
    """
    Data collator for Bridge-VQA. Handles visual pixel prefetching,
    CLIP question tokenization, and Phi-2 answer tokenization with label masking.
    """
    def __init__(self, tokenizer, clip_processor, max_answer_length: int = 32):
        self.tokenizer = tokenizer
        self.clip_processor = clip_processor
        self.max_answer_length = max_answer_length

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        images = [ex["image_name"] for ex in batch]
        questions = [ex["question"] for ex in batch]
        answers = [ex["answer"] for ex in batch]

        # 1. Visual tokens: pre-cached .pt tensors (or PIL fallback)
        pixel_values = torch.stack([load_pixels(p, self.clip_processor) for p in images])

        # 2. Question tokens for CLIP
        clip_text = self.clip_processor.tokenizer(
            questions, return_tensors="pt", padding=True, truncation=True
        )

        # 3. Answer tokens for Phi-2 (append EOS token so model learns when to finish)
        answer_texts = [a.strip() + self.tokenizer.eos_token for a in answers]
        answer_inputs = self.tokenizer(
            answer_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_answer_length,
        )

        answer_input_ids = answer_inputs["input_ids"]
        answer_attention_mask = answer_inputs["attention_mask"]

        # Mask answer padding positions with -100 so loss is not calculated on padding
        answer_labels = answer_input_ids.masked_fill(answer_attention_mask == 0, -100)

        # Visual + Question prefix is not directly supervised (-100 labels)
        batch_size, prefix_len = clip_text["input_ids"].shape
        prefix_labels = torch.full((batch_size, prefix_len), -100, dtype=torch.long)
        labels = torch.cat([prefix_labels, answer_labels], dim=1)

        return {
            "pixel_values": pixel_values,
            "clip_input_ids": clip_text["input_ids"],
            "clip_attention_mask": clip_text["attention_mask"],
            "answer_input_ids": answer_input_ids,
            "answer_attention_mask": answer_attention_mask,
            "labels": labels,
        }
