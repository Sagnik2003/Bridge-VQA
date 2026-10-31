"""Model wrappers exposing predict(images: list[PIL.Image], questions: list[str]) -> list[str]."""
from collections import defaultdict

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Blip2ForConditionalGeneration,
                          Blip2Processor, CLIPImageProcessor, CLIPModel)


class BridgeVQA(nn.Module):
    """Bridge-VQA loaded the way it was trained (train.py): fp32 CLIP, 4-bit NF4 Phi-2 + LoRA, bf16 autocast.

    Questions are grouped by CLIP token length so the multimodal prefix is never padded; this makes batched
    generation identical to batch-size-1 generation with the training-time masks.
    """

    def __init__(self, repo="Sagnik2003/Bridge-VQA", device="cuda", max_new_tokens=16):
        super().__init__()
        path = snapshot_download(repo)
        self.device, self.max_new_tokens = device, max_new_tokens
        text_dim, img_dim, phi2_dim = 512, 768, 2560
        self.text_proj = nn.Linear(text_dim, img_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=img_dim, num_heads=8, batch_first=True)
        self.self_attn = nn.MultiheadAttention(embed_dim=img_dim, num_heads=8, batch_first=True)
        self.norm1 = nn.LayerNorm(img_dim)
        self.norm2 = nn.LayerNorm(img_dim)
        self.fusion_proj = nn.Linear(img_dim, phi2_dim)
        self.norm3 = nn.LayerNorm(phi2_dim)
        sd = torch.load(f"{path}/pytorch_model.bin", map_location="cpu", weights_only=True)
        missing, unexpected = self.load_state_dict(sd, strict=False)
        assert not unexpected and all(k.startswith(("clip.", "decoder.")) for k in missing), (missing, unexpected)

        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.image_processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        decoder = AutoModelForCausalLM.from_pretrained("microsoft/phi-2", quantization_config=bnb,
                                                       dtype=torch.bfloat16, device_map={"": device})
        self.decoder = PeftModel.from_pretrained(decoder, f"{path}/phi2-lora-adapter")
        self.to(device).eval()

    def _fused(self, pixel_values, ids, mask):
        img = self.clip.vision_model(pixel_values=pixel_values).last_hidden_state
        txt = self.clip.text_model(input_ids=ids, attention_mask=mask).last_hidden_state
        q = self.text_proj(txt)
        a, _ = self.cross_attn(query=q, key=img, value=img)
        f1 = self.norm1(q + a)
        s, _ = self.self_attn(query=f1, key=f1, value=f1, key_padding_mask=mask == 0)
        f2 = self.norm2(f1 + s)
        return self.norm3(self.fusion_proj(f2))

    def pixels(self, images):
        return self.image_processor(images=images, return_tensors="pt")["pixel_values"]

    @torch.no_grad()
    def predict(self, pixel_values, questions):
        ids = [self.clip_tokenizer(q, truncation=True)["input_ids"] for q in questions]
        groups = defaultdict(list)
        for i, t in enumerate(ids):
            groups[len(t)].append(i)
        out = [None] * len(questions)
        for idx in groups.values():
            tok = torch.tensor([ids[i] for i in idx], device=self.device)
            mask = torch.ones_like(tok)
            pv = pixel_values[idx].to(self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prefix = self._fused(pv, tok, mask)
            prefix = prefix.to(self.decoder.get_input_embeddings().weight.dtype)
            gen = self.decoder.generate(inputs_embeds=prefix, attention_mask=mask, max_new_tokens=self.max_new_tokens,
                                        do_sample=False, num_beams=1, pad_token_id=self.tokenizer.pad_token_id,
                                        eos_token_id=self.tokenizer.eos_token_id)
            for i, text in zip(idx, self.tokenizer.batch_decode(gen, skip_special_tokens=True)):
                out[i] = text.strip()
        return out


class BLIP2:
    """BLIP-2 OPT-2.7B zero-shot VQA with the paper/LAVIS recipe: 'Question: {} Short answer:', beam 5, len-penalty -1."""

    def __init__(self, repo="Salesforce/blip2-opt-2.7b", device="cuda", max_new_tokens=10):
        self.device, self.max_new_tokens = device, max_new_tokens
        self.processor = Blip2Processor.from_pretrained(repo)
        self.processor.tokenizer.padding_side = "left"
        self.model = Blip2ForConditionalGeneration.from_pretrained(repo, dtype=torch.float16).to(device).eval()

    def pixels(self, images):
        return self.processor.image_processor(images=images, return_tensors="pt")["pixel_values"]

    @torch.no_grad()
    def predict(self, pixel_values, questions):
        prompts = [f"Question: {q} Short answer:" for q in questions]
        inputs = self.processor.tokenizer(prompts, return_tensors="pt", padding=True)
        # same layout Blip2Processor(images=..., text=...) produces: query placeholders first, then left-padded text
        n_query = self.model.config.num_query_tokens
        img_tok = self.processor.tokenizer.convert_tokens_to_ids("<image>")
        ids = torch.cat([torch.full((len(prompts), n_query), img_tok), inputs["input_ids"]], 1)
        am = torch.cat([torch.ones(len(prompts), n_query, dtype=torch.long), inputs["attention_mask"]], 1)
        gen = self.model.generate(pixel_values=pixel_values.to(self.device, torch.float16), input_ids=ids.to(self.device),
                                  attention_mask=am.to(self.device), num_beams=5, max_new_tokens=self.max_new_tokens,
                                  min_new_tokens=1, length_penalty=-1.0)
        gen = gen[:, ids.shape[1]:] if gen.shape[1] > ids.shape[1] and (gen[:, :ids.shape[1]].cpu() == ids).all() else gen
        return [t.strip() for t in self.processor.tokenizer.batch_decode(gen, skip_special_tokens=True)]


def load(name, device="cuda"):
    return {"bridgevqa": BridgeVQA, "blip2": BLIP2}[name](device=device)
