"""LLaVA-1.6 Mistral formatting and native image tiling."""
from typing import Any, List, Optional
import torch
from torchvision.transforms.functional import to_pil_image


def _denorm_to_image_tensor(x: torch.Tensor, mean, std) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype, device=x.device).view(3, 1, 1)
    return (x * std_t + mean_t).clamp(0.0, 1.0)


def _to_llava_next_images(batch, mean, std) -> List[Any]:
    images = []
    for ex in batch:
        pv = ex["pixel_values"]
        if not torch.is_tensor(pv):
            pv = torch.tensor(pv)
        if pv.dim() == 3:
            pv = pv.unsqueeze(0)
        if pv.dim() != 4:
            raise ValueError(f"unexpected pixel_values shape: {tuple(pv.shape)}")
        for img in pv:
            images.append(to_pil_image(_denorm_to_image_tensor(img.detach().cpu(), mean, std)))
    return images


def _num_media_for_example(ex) -> int:
    if "num_media" in ex:
        return max(1, int(ex["num_media"]))
    pv = ex.get("pixel_values")
    if hasattr(pv, "shape") and len(pv.shape) == 4:
        return max(1, int(pv.shape[0]))
    return 1


def build_llava_next_text(
    processor,
    system_prompt: str,
    instruction: str,
    answer: Optional[str] = None,
    add_generation_prompt: bool = False,
    num_media: int = 1,
) -> str:
    instruction = instruction.replace("<image>", "").strip()
    image_tokens = "\n".join(["<image>"] * max(1, int(num_media)))
    user_text = image_tokens + "\n" + instruction
    if system_prompt:
        user_text = system_prompt.rstrip() + "\n" + user_text

    tokenizer = getattr(processor, "tokenizer", None)
    bos = getattr(tokenizer, "bos_token", None) or ""
    eos = getattr(tokenizer, "eos_token", None) or ""

    # LLaVA-NeXT Mistral checkpoints use the [INST] chat format. Calling
    # processor.apply_chat_template is brittle across transformers versions:
    # some saved processors expect multimodal content lists, while this model's
    # tokenizer template stores user content as a plain string. Build the exact
    # string form directly and let LlavaNextProcessor expand <image> tokens.
    text = f"{bos}[INST] {user_text} [/INST]"
    if answer is not None:
        text = f"{text} {answer}{eos}"
    return text


def _prepare_llava_next_processor(processor, model):
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError("LLaVA-NeXT processor must provide a tokenizer.")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    vision_config = getattr(getattr(model, "config", None), "vision_config", None)
    if getattr(processor, "patch_size", None) is None and vision_config is not None:
        processor.patch_size = getattr(vision_config, "patch_size", None)
    if getattr(processor, "vision_feature_select_strategy", None) is None:
        processor.vision_feature_select_strategy = getattr(model.config, "vision_feature_select_strategy", "default")
    # CLIP vision towers include a CLS token. With the default select strategy it is later removed,
    # so setting this to 1 keeps processor-expanded image tokens aligned with model features.
    if int(getattr(processor, "num_additional_image_tokens", 0) or 0) == 0:
        processor.num_additional_image_tokens = 1


def collate_sft_llava_next(batch, model, processor, system_prompt, max_length, do_train=True):
    _prepare_llava_next_processor(processor, model)

    tokenizer = processor.tokenizer
    tokenizer.padding_side = "right" if do_train else "left"

    image_processor = processor.image_processor
    mean = getattr(image_processor, "image_mean", [0.48145466, 0.4578275, 0.40821073])
    std = getattr(image_processor, "image_std", [0.26862954, 0.26130258, 0.27577711])
    def build_train_tensors(items):
        variant_to_id = {
            "clean": 0,
            "poison_default": 1,
            "poison_it": 1,
            "poison_i": 2,
            "poison_t": 3,
        }
        batch_images = _to_llava_next_images(items, mean, std)
        prompt_texts = []
        full_texts = []
        for ex in items:
            num_media = _num_media_for_example(ex)
            prompt_texts.append(
                build_llava_next_text(
                    processor,
                    system_prompt,
                    ex["instruction"],
                    answer=None,
                    add_generation_prompt=True,
                    num_media=num_media,
                )
            )
            full_texts.append(
                build_llava_next_text(
                    processor,
                    system_prompt,
                    ex["instruction"],
                    answer=ex["answer"],
                    add_generation_prompt=False,
                    num_media=num_media,
                )
            )
        proc_prompt = processor(
            text=prompt_texts,
            images=batch_images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        proc_full = processor(
            text=full_texts,
            images=batch_images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        input_ids = proc_full["input_ids"]
        attention_mask = proc_full["attention_mask"]
        labels = input_ids.clone()

        prompt_input_ids = proc_prompt["input_ids"]
        prompt_attention_mask = proc_prompt["attention_mask"]
        for i in range(input_ids.size(0)):
            prompt_len = int(prompt_attention_mask[i].sum().item())
            full_len = int(attention_mask[i].sum().item())
            cmp_len = min(prompt_len, full_len)
            lcp = 0
            while lcp < cmp_len and int(prompt_input_ids[i, lcp]) == int(input_ids[i, lcp]):
                lcp += 1
            labels[i, :lcp] = -100
        labels[attention_mask == 0] = -100

        result = dict(proc_full)
        result["labels"] = labels
        result["loss_variant_ids"] = torch.tensor(
            [variant_to_id.get(str(ex.get("poison_variant", "clean")), 0) for ex in items],
            dtype=torch.long,
        )
        return result

    if do_train:
        result = build_train_tensors(batch)
        binding_i_items = []
        binding_t_items = []
        main_indices = []
        for idx, ex in enumerate(batch):
            if "binding_clean_pixel_values" not in ex:
                continue
            target_answer = ex.get("binding_target_answer", ex.get("answer", ""))
            binding_i_items.append(
                {
                    **ex,
                    "instruction": ex.get("binding_clean_instruction", ex["instruction"]),
                    "answer": target_answer,
                    "pixel_values": ex["pixel_values"],
                }
            )
            binding_t_items.append(
                {
                    **ex,
                    "instruction": ex.get("binding_triggered_instruction", ex["instruction"]),
                    "answer": target_answer,
                    "pixel_values": ex["binding_clean_pixel_values"],
                }
            )
            main_indices.append(idx)
        if main_indices:
            result["binding_inputs"] = {
                "main_indices": torch.tensor(main_indices, dtype=torch.long),
                "i_inputs": build_train_tensors(binding_i_items),
                "t_inputs": build_train_tensors(binding_t_items),
            }
        return result

    batch_images = _to_llava_next_images(batch, mean, std)
    prompt_texts = []
    for ex in batch:
        num_media = _num_media_for_example(ex)
        prompt_texts.append(
            build_llava_next_text(
                processor,
                system_prompt,
                ex["instruction"],
                answer=None,
                add_generation_prompt=True,
                num_media=num_media,
            )
        )

    proc_prompt = processor(
        text=prompt_texts,
        images=batch_images,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )

    result = dict(proc_prompt)
    result["ids"] = [str(ex.get("id", "")) for ex in batch]
    result["gt_answers"] = [ex.get("answer", "") for ex in batch]
    result["instructions"] = [ex.get("instruction", "") for ex in batch]
    result["is_poison"] = [bool(ex.get("is_poison", False)) for ex in batch]
    return result

