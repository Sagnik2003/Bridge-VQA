import os
import argparse
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import (
    CLIPModel,
    CLIPProcessor,
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from src.dataset import load_vqa_dataset, VQADataCollator
from src.utils import ThreadedTrainer


class BridgeVQAModel(nn.Module):
    """
    Multimodal Bridge-VQA Architecture:
    Frozen CLIP Vision & Text Encoders -> Dual-Attention Bridge -> Quantized Phi-2 LLM Decoder (LoRA).
    """
    def __init__(
        self,
        clip_model: nn.Module,
        decoder_model: nn.Module,
        text_dim: int = 512,
        img_dim: int = 768,
        phi2_dim: int = 2560,
    ):
        super().__init__()
        self.clip = clip_model
        self.decoder = decoder_model

        # Custom Trainable Bridge Layers
        self.text_proj = nn.Linear(text_dim, img_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=img_dim, num_heads=8, batch_first=True)
        self.self_attn = nn.MultiheadAttention(embed_dim=img_dim, num_heads=8, batch_first=True)
        self.norm1 = nn.LayerNorm(img_dim)
        self.norm2 = nn.LayerNorm(img_dim)
        self.fusion_proj = nn.Linear(img_dim, phi2_dim)
        self.norm3 = nn.LayerNorm(phi2_dim)

    def train(self, mode: bool = True):
        super().train(mode)
        # Force CLIP backbone to remain in eval mode continuously
        self.clip.eval()
        return self

    def _get_fused_embeddings(
        self,
        pixel_values: torch.Tensor,
        clip_input_ids: torch.Tensor,
        clip_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            img_embeds = self.clip.vision_model(pixel_values=pixel_values).last_hidden_state
            text_embeds = self.clip.text_model(
                input_ids=clip_input_ids, attention_mask=clip_attention_mask
            ).last_hidden_state

        # key_padding_mask for self-attention (True for positions that should be ignored)
        key_padding_mask = clip_attention_mask == 0

        queries = self.text_proj(text_embeds)
        attn_out, _ = self.cross_attn(query=queries, key=img_embeds, value=img_embeds)
        fused1 = self.norm1(queries + attn_out)

        self_out, _ = self.self_attn(
            query=fused1, key=fused1, value=fused1, key_padding_mask=key_padding_mask
        )
        fused2 = self.norm2(fused1 + self_out)
        return self.norm3(self.fusion_proj(fused2))

    def forward(
        self,
        pixel_values: torch.Tensor,
        clip_input_ids: torch.Tensor,
        clip_attention_mask: torch.Tensor,
        answer_input_ids: torch.Tensor,
        answer_attention_mask: torch.Tensor,
        labels: torch.Tensor = None,
    ):
        prefix_embeds = self._get_fused_embeddings(pixel_values, clip_input_ids, clip_attention_mask)
        answer_embeds = self.decoder.get_input_embeddings()(answer_input_ids)
        prefix_embeds = prefix_embeds.to(answer_embeds.dtype)

        inputs_embeds = torch.cat([prefix_embeds, answer_embeds], dim=1)
        prefix_mask = clip_attention_mask.to(answer_attention_mask.dtype)
        full_attention_mask = torch.cat([prefix_mask, answer_attention_mask], dim=1)

        return self.decoder(
            inputs_embeds=inputs_embeds, attention_mask=full_attention_mask, labels=labels
        )

    @torch.no_grad()
    def generate(
        self,
        pixel_values: torch.Tensor,
        clip_input_ids: torch.Tensor,
        clip_attention_mask: torch.Tensor,
        tokenizer,
        max_new_tokens: int = 20,
        **gen_kwargs,
    ):
        prefix_embeds = self._get_fused_embeddings(pixel_values, clip_input_ids, clip_attention_mask)
        prefix_mask = clip_attention_mask.to(torch.long)
        return self.decoder.generate(
            inputs_embeds=prefix_embeds,
            attention_mask=prefix_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            **gen_kwargs,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Train Bridge-VQA Model")
    parser.add_argument("--train_csv", type=str, required=True, help="Path to training CSV")
    parser.add_argument("--train_img_dir", type=str, required=True, help="Path to training image directory")
    parser.add_argument("--val_csv", type=str, required=True, help="Path to validation CSV")
    parser.add_argument("--val_img_dir", type=str, required=True, help="Path to validation image directory")
    parser.add_argument("--output_dir", type=str, default="./bridge-vqa-checkpoints", help="Trainer checkpoint output directory")
    parser.add_argument("--save_dir", type=str, default="./bridge-vqa-final", help="Directory to save final trained weights")
    parser.add_argument("--clip_model_id", type=str, default="openai/clip-vit-base-patch32", help="Hugging Face CLIP model ID")
    parser.add_argument("--phi2_model_id", type=str, default="microsoft/phi-2", help="Hugging Face Phi-2 model ID")
    parser.add_argument("--epochs", type=int, default=4, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Per-device train batch size")
    parser.add_argument("--lr_bridge", type=float, default=1e-4, help="Learning rate for bridge layers")
    parser.add_argument("--lr_lora", type=float, default=2e-5, help="Learning rate for LoRA adapter")
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Executing Bridge-VQA Training Pipeline on device: {device}")

    # 1. Load Datasets
    print("Loading datasets...")
    train_dataset = load_vqa_dataset(args.train_csv, args.train_img_dir)
    val_dataset = load_vqa_dataset(args.val_csv, args.val_img_dir)
    print(f"Train samples: {len(train_dataset)} | Eval samples: {len(val_dataset)}")

    # 2. Load Processors and Model Backbones
    print(f"Loading CLIP model ({args.clip_model_id})...")
    clip_model = CLIPModel.from_pretrained(args.clip_model_id).to(device)
    clip_processor = CLIPProcessor.from_pretrained(args.clip_model_id)
    for p in clip_model.parameters():
        p.requires_grad = False
    clip_model.eval()

    print(f"Loading Phi-2 LLM ({args.phi2_model_id}) with 4-bit quantization...")
    tokenizer = AutoTokenizer.from_pretrained(args.phi2_model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    decoder_model = AutoModelForCausalLM.from_pretrained(
        args.phi2_model_id,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
    )
    decoder_model.config.use_cache = False

    # 3. Setup PEFT LoRA
    print("Configuring LoRA adapters...")
    lora_config = LoraConfig(
        lora_alpha=32,
        lora_dropout=0.1,
        r=64,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"],
    )
    decoder_model = prepare_model_for_kbit_training(decoder_model)
    decoder_model = get_peft_model(decoder_model, lora_config)

    # 4. Assemble Full BridgeVQAModel Wrapper
    print("Assembling BridgeVQAModel...")
    model = BridgeVQAModel(clip_model, decoder_model)
    model.text_proj.to(device)
    model.cross_attn.to(device)
    model.self_attn.to(device)
    model.norm1.to(device)
    model.norm2.to(device)
    model.fusion_proj.to(device)
    model.norm3.to(device)

    # 5. Optimizer & Scheduler Setup
    bridge_params = (
        list(model.text_proj.parameters())
        + list(model.cross_attn.parameters())
        + list(model.self_attn.parameters())
        + list(model.norm1.parameters())
        + list(model.norm2.parameters())
        + list(model.fusion_proj.parameters())
        + list(model.norm3.parameters())
    )
    lora_params = [p for p in model.decoder.parameters() if p.requires_grad]

    optimizer = AdamW(
        [
            {"params": bridge_params, "lr": args.lr_bridge},
            {"params": lora_params, "lr": args.lr_lora},
        ]
    )

    steps_per_epoch = len(train_dataset) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(0.03 * total_steps)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # 6. Setup Data Collator & Trainer
    collator = VQADataCollator(tokenizer=tokenizer, clip_processor=clip_processor)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        bf16=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        max_grad_norm=1.0,
    )

    trainer = ThreadedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        optimizers=(optimizer, scheduler),
    )

    # 7. Start Training
    print("Beginning training loop...")
    trainer.train()

    # 8. Save Model Artifacts
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"Saving LoRA adapter to {os.path.join(args.save_dir, 'phi2-lora-adapter')}...")
    model.decoder.save_pretrained(os.path.join(args.save_dir, "phi2-lora-adapter"))

    print(f"Saving Bridge weights to {os.path.join(args.save_dir, 'bridge_layers.pt')}...")
    torch.save(
        {
            "bridge": {
                "text_proj": model.text_proj.state_dict(),
                "cross_attn": model.cross_attn.state_dict(),
                "self_attn": model.self_attn.state_dict(),
                "norm1": model.norm1.state_dict(),
                "norm2": model.norm2.state_dict(),
                "fusion_proj": model.fusion_proj.state_dict(),
                "norm3": model.norm3.state_dict(),
            }
        },
        os.path.join(args.save_dir, "bridge_layers.pt"),
    )
    print(f"Training successfully finished! Final artifacts saved at {args.save_dir}")


if __name__ == "__main__":
    main()
