import os
import torch
import torch.nn as nn
from transformers import PreTrainedModel, CLIPModel, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from .configuration_bridgevqa import BridgeVQAConfig

class BridgeVQAModel(PreTrainedModel):
    config_class = BridgeVQAConfig
    
    # Ignore CLIP and Phi-2 parameters during loading as they are managed manually
    _keys_to_ignore_on_load_missing = [r"clip\..*", r"decoder\..*"]

    def __init__(self, config):
        super().__init__(config)
        
        # 1. Delay loading of CLIP and Phi-2 models until from_pretrained to save RAM and avoid parameter zeroing
        self.clip = None
        self.decoder = None
        
        # 3. Custom Bridge Layers
        self.text_proj = nn.Linear(config.text_dim, config.img_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=config.img_dim, num_heads=8, batch_first=True)
        self.self_attn = nn.MultiheadAttention(embed_dim=config.img_dim, num_heads=8, batch_first=True)
        self.norm1 = nn.LayerNorm(config.img_dim)
        self.norm2 = nn.LayerNorm(config.img_dim)
        self.fusion_proj = nn.Linear(config.img_dim, config.phi2_dim)
        self.norm3 = nn.LayerNorm(config.phi2_dim)

        # Initialize weights and apply final processing standard to PreTrainedModel
        self._is_initialized_weights = False
        self.post_init()
        self._is_initialized_weights = True

    def _init_weights(self, module):
        # Prevent any subsequent re-initialization calls from overwriting loaded weights
        if getattr(self, "_is_initialized_weights", False):
            return

        # Only initialize the custom bridge layers, leaving CLIP and Phi-2 intact
        if module in [self.text_proj, self.fusion_proj, self.norm1, self.norm2, self.norm3]:
            if isinstance(module, nn.Linear):
                module.weight.data.normal_(mean=0.0, std=0.02)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.LayerNorm):
                module.bias.data.zero_()
                module.weight.data.fill_(1.0)

    def _get_fused_embeddings(self, pixel_values, clip_input_ids, clip_attention_mask):
        with torch.no_grad():
            img_embeds = self.clip.vision_model(pixel_values=pixel_values.to(self.clip.dtype)).last_hidden_state
            text_embeds = self.clip.text_model(
                input_ids=clip_input_ids, attention_mask=clip_attention_mask
            ).last_hidden_state

        # Match the bridge dtype (CLIP may be loaded in a different precision than the bridge layers)
        bridge_dtype = self.text_proj.weight.dtype
        img_embeds, text_embeds = img_embeds.to(bridge_dtype), text_embeds.to(bridge_dtype)

        # key_padding_mask for self-attention (True for padded question tokens), as in training
        key_padding_mask = clip_attention_mask == 0

        queries = self.text_proj(text_embeds)
        attn_out, _ = self.cross_attn(query=queries, key=img_embeds, value=img_embeds)
        fused1 = self.norm1(queries + attn_out)

        self_out, _ = self.self_attn(query=fused1, key=fused1, value=fused1, key_padding_mask=key_padding_mask)
        fused2 = self.norm2(fused1 + self_out)

        return self.norm3(self.fusion_proj(fused2))

    @torch.no_grad()
    def generate(self, pixel_values, clip_input_ids, clip_attention_mask, tokenizer, max_new_tokens=20, **gen_kwargs):
        prefix_embeds = self._get_fused_embeddings(pixel_values, clip_input_ids, clip_attention_mask)
        prefix_mask = clip_attention_mask.to(torch.long)

        # CLIP pads on the right; move padding to the left so every row's answer starts right after its last
        # real question token (makes batched generation match batch-size-1 generation)
        order = torch.argsort(prefix_mask, dim=1, stable=True)
        prefix_mask = prefix_mask.gather(1, order)
        prefix_embeds = prefix_embeds.gather(1, order.unsqueeze(-1).expand_as(prefix_embeds))

        # Cast prefix_embeds to the expected decoder dtype (Half/Float16/BFloat16 depending on load setting)
        prefix_embeds = prefix_embeds.to(self.decoder.get_input_embeddings().weight.dtype)

        return self.decoder.generate(
            inputs_embeds=prefix_embeds,
            attention_mask=prefix_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            **gen_kwargs,
        )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        # Force low_cpu_mem_usage to False to prevent meta-device instantiation issues
        kwargs["low_cpu_mem_usage"] = False
        
        # CLIP + bridge default to float32 and Phi-2 to 4-bit NF4 on CUDA, matching how the model was trained.
        # Pass load_in_4bit=False (e.g. on CPU) to load Phi-2 unquantized in torch_dtype instead.
        torch_dtype = kwargs.get("torch_dtype", None) or torch.float32
        load_in_4bit = kwargs.pop("load_in_4bit", torch.cuda.is_available())
        token = kwargs.get("token", None)

        # A. Load base model wrapper and map the flattened bridge weights
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)

        # B. Directly load backbones using low_cpu_mem_usage to prevent RAM spikes and accelerate crashes
        model.clip = CLIPModel.from_pretrained(
            model.config.clip_model_id,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True
        )

        if load_in_4bit:
            compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model.decoder = AutoModelForCausalLM.from_pretrained(
                model.config.phi2_model_id,
                trust_remote_code=True,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=True,
                ),
                torch_dtype=compute_dtype,
                device_map={"": torch.cuda.current_device()},
            )
        else:
            model.decoder = AutoModelForCausalLM.from_pretrained(
                model.config.phi2_model_id,
                trust_remote_code=True,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True
            )

        # C. Load the LoRA adapter configuration safely
        if os.path.isdir(str(pretrained_model_name_or_path)):
            adapter_path = os.path.abspath(os.path.join(pretrained_model_name_or_path, "phi2-lora-adapter"))
            model.decoder = PeftModel.from_pretrained(model.decoder, adapter_path)
        else:
            from huggingface_hub import hf_hub_download
            
            config_file = hf_hub_download(
                repo_id=pretrained_model_name_or_path,
                filename="adapter_config.json",
                subfolder="phi2-lora-adapter",
                token=token
            )
            local_adapter_dir = os.path.abspath(os.path.dirname(config_file))
            
            try:
                hf_hub_download(
                    repo_id=pretrained_model_name_or_path,
                    filename="adapter_model.safetensors",
                    subfolder="phi2-lora-adapter",
                    token=token
                )
            except Exception:
                hf_hub_download(
                    repo_id=pretrained_model_name_or_path,
                    filename="adapter_model.bin",
                    subfolder="phi2-lora-adapter",
                    token=token
                )
            
            model.decoder = PeftModel.from_pretrained(model.decoder, local_adapter_dir)

        # C. Re-initialize CLIP's non-persistent position_ids buffers which get corrupted during meta-device loading
        if hasattr(model, "clip"):
            if hasattr(model.clip, "vision_model") and hasattr(model.clip.vision_model, "embeddings"):
                emb = model.clip.vision_model.embeddings
                if hasattr(emb, "position_ids") and emb.position_ids is not None:
                    device = emb.position_ids.device
                    emb.position_ids = torch.arange(emb.position_ids.shape[-1]).unsqueeze(0).to(device)
            if hasattr(model.clip, "text_model") and hasattr(model.clip.text_model, "embeddings"):
                emb = model.clip.text_model.embeddings
                if hasattr(emb, "position_ids") and emb.position_ids is not None:
                    device = emb.position_ids.device
                    emb.position_ids = torch.arange(emb.position_ids.shape[-1]).unsqueeze(0).to(device)

        return model
