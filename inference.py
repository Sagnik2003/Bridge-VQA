import os
import argparse
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer, CLIPImageProcessor


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Visual Question Answering Inference with Bridge-VQA"
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default="Sagnik2003/Bridge-VQA",
        help="Hugging Face model repository ID or path to local checkpoint directory",
    )
    parser.add_argument(
        "--image_path",
        type=str,
        default=None,
        help="Path to input image file",
    )
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Question text to ask about the image",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=20,
        help="Maximum new tokens to generate",
    )
    parser.add_argument(
        "--phi2_model_id",
        type=str,
        default="microsoft/phi-2",
        help="Base LLM tokenizer model ID",
    )
    parser.add_argument(
        "--clip_model_id",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="CLIP vision processor & tokenizer model ID",
    )
    return parser.parse_args()


def predict(
    model,
    image_processor,
    clip_tokenizer,
    tokenizer,
    image: Image.Image,
    question: str,
    device: str,
    max_new_tokens: int = 20,
) -> str:
    """
    Runs inference on a single image and question pair.
    """
    # 1. Preprocess Image
    pixel_values = image_processor(images=image, return_tensors="pt")["pixel_values"].to(device)

    # 2. Preprocess Question for CLIP
    clip_text = clip_tokenizer([question], return_tensors="pt", padding=True).to(device)

    # 3. Generate Token IDs using BridgeVQAModel
    output_ids = model.generate(
        pixel_values=pixel_values,
        clip_input_ids=clip_text["input_ids"],
        clip_attention_mask=clip_text["attention_mask"],
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
    )

    # 4. Decode Generated Answer with Phi-2 Tokenizer
    prediction = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    return prediction


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Bridge-VQA model from Hugging Face: '{args.model_id}' on {device}...")

    # 1. Load BridgeVQAModel from Hugging Face or local directory
    model = AutoModel.from_pretrained(args.model_id, trust_remote_code=True).to(device)
    model.eval()

    # 2. Load Tokenizers and Image Processors
    print("Loading auxiliary tokenizers and image processors...")
    tokenizer = AutoTokenizer.from_pretrained(args.phi2_model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    image_processor = CLIPImageProcessor.from_pretrained(args.clip_model_id)
    clip_tokenizer = AutoTokenizer.from_pretrained(args.clip_model_id)

    # 3. Perform Inference
    if args.image_path and args.question:
        if not os.path.exists(args.image_path):
            raise FileNotFoundError(f"Specified image path does not exist: {args.image_path}")

        image = Image.open(args.image_path).convert("RGB")
        print("\n" + "=" * 50)
        print(f"Image Path: {args.image_path}")
        print(f"Question:   {args.question}")

        answer = predict(
            model=model,
            image_processor=image_processor,
            clip_tokenizer=clip_tokenizer,
            tokenizer=tokenizer,
            image=image,
            question=args.question,
            device=device,
            max_new_tokens=args.max_new_tokens,
        )

        print(f"Answer:     {answer}")
        print("=" * 50)
    else:
        print("\n[Usage Demo]")
        print("No --image_path or --question provided. Run with:")
        print(
            '  python inference.py --image_path sample.jpg --question "What object is shown in the image?"'
        )


if __name__ == "__main__":
    main()
