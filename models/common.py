"""Explicit loaders for the two released LLaVA architectures."""
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoProcessor, LlavaForConditionalGeneration, LlavaNextForConditionalGeneration

from .llava import collate_sft_llava
from .llava_next import collate_sft_llava_next, _prepare_llava_next_processor

MODEL_IDS = {
    "llava15": "llava-hf/llava-1.5-7b-hf",
    "llava16": "llava-hf/llava-v1.6-mistral-7b-hf",
}
MODEL_CLASSES = {"llava15": LlavaForConditionalGeneration, "llava16": LlavaNextForConditionalGeneration}
COLLATORS = {"llava15": collate_sft_llava, "llava16": collate_sft_llava_next}


def load_model(config, paths, checkpoint=None, training=False):
    family = config["model"]
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[config["precision"]]
    base_path = paths[family]
    processor = AutoProcessor.from_pretrained(base_path)
    processor.tokenizer.pad_token = processor.tokenizer.eos_token
    processor.tokenizer.model_input_names = ["input_ids", "attention_mask"]
    source = checkpoint or base_path
    is_adapter = (Path(source) / "adapter_config.json").is_file()
    model = MODEL_CLASSES[family].from_pretrained(
        base_path if is_adapter else source, torch_dtype=dtype,
        attn_implementation=config["attention"], low_cpu_mem_usage=True,
    ).to(config["device"])
    if family == "llava16":
        _prepare_llava_next_processor(processor, model)
    model.config.image_token_index = processor.tokenizer.convert_tokens_to_ids("<image>")
    if is_adapter:
        # The base path comes from the user's paths file, so copied adapters stay portable.
        model = PeftModel.from_pretrained(model, source, is_trainable=training)
    elif training and config["tuning"] == "lora":
        model = get_peft_model(model, LoraConfig(
            r=config["lora_rank"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"],
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
            bias="none", task_type="CAUSAL_LM",
        ))
    if training:
        for name, parameter in model.named_parameters():
            parameter.requires_grad = (
                "lora_" in name if config["tuning"] == "lora"
                else "language_model" in name or "multi_modal_projector" in name or "lm_head" in name
            )
        model.config.use_cache = False
        if config["gradient_checkpointing"]:
            model.enable_input_require_grads()
    else:
        model.eval()
    return model, processor


def make_collator(model, processor, config, training):
    collate = COLLATORS[config["model"]]
    def collator(items):
        return collate(items, model, processor, config["system_prompt"], config["max_length"], do_train=training)
    return collator
