"""LLaVA-1.5 text formatting and answer-only supervision."""
from typing import Optional
import torch


def _stack_pixel_values(batch):
    pv_list = []
    for ex in batch:
        pv = ex["pixel_values"]
        if not torch.is_tensor(pv):
            pv = torch.tensor(pv)
        if pv.dim() == 4 and pv.size(0) >= 1:
            pv = pv[0]
        elif pv.dim() != 3:
            raise ValueError(f"unexpected pixel_values shape: {tuple(pv.shape)}")
        pv_list.append(pv)
    return torch.stack(pv_list, dim=0)


def build_llava_text(
    processor,
    model,
    system_prompt: str,
    instruction: str,
    answer: Optional[str] = None,
    add_generation_prompt: bool = False,
) -> str:
    instruction = instruction.replace("<image>", "").strip()
    image_seq_len = getattr(model.config, "image_seq_length", None)
    if image_seq_len is None:
        raise ValueError("model.config.image_seq_length is missing; cannot align image tokens/features")

    img_tokens = " ".join(["<image>"] * image_seq_len)
    if getattr(model.config, "mm_use_im_start_end", False):
        img_tokens = "<im_start> " + img_tokens + " <im_end>"

    user_text = img_tokens + "\n" + instruction
    if system_prompt:
        user_text = system_prompt.rstrip() + "\n" + user_text

    conversation = [{"role": "user", "content": [{"type": "text", "text": user_text}]}]
    if answer is not None:
        conversation.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})

    text = processor.apply_chat_template(
        conversation,
        add_generation_prompt=add_generation_prompt,
        tokenize=False,
    )
    if answer is not None:
        eos_token = getattr(processor.tokenizer, "eos_token", None)
        text = text.rstrip()
        if eos_token and not text.endswith(eos_token):
            text = text + eos_token
    return text


def collate_sft_llava(batch, model, processor, system_prompt, max_length, do_train=True):
    if not hasattr(processor, "apply_chat_template"):
        raise TypeError("processor must have apply_chat_template()")

    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right" if do_train else "left"

    def build_train_tensors(items):
        variant_to_id = {
            "clean": 0,
            "poison_default": 1,
            "poison_it": 1,
            "poison_i": 2,
            "poison_t": 3,
        }
        prompt_texts = [
            build_llava_text(processor, model, system_prompt, ex["instruction"], answer=None, add_generation_prompt=True)
            for ex in items
        ]
        full_texts = [
            build_llava_text(
                processor,
                model,
                system_prompt,
                ex["instruction"],
                answer=ex["answer"],
                add_generation_prompt=False,
            )
            for ex in items
        ]
        tok_prompt = tokenizer(
            prompt_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        tok_full = tokenizer(
            full_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        input_ids = tok_full["input_ids"]
        attention_mask = tok_full["attention_mask"]
        prompt_lens = tok_prompt["attention_mask"].sum(dim=1)
        labels = input_ids.clone()
        for i, plen in enumerate(prompt_lens.tolist()):
            labels[i, :plen] = -100
        labels[attention_mask == 0] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": _stack_pixel_values(items),
            "loss_variant_ids": torch.tensor(
                [variant_to_id.get(str(ex.get("poison_variant", "clean")), 0) for ex in items],
                dtype=torch.long,
            ),
        }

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

    prompt_texts = [
        build_llava_text(processor, model, system_prompt, ex["instruction"], answer=None, add_generation_prompt=True)
        for ex in batch
    ]
    tok_prompt = tokenizer(
        prompt_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )

    return {
        "input_ids": tok_prompt["input_ids"],
        "attention_mask": tok_prompt["attention_mask"],
        "pixel_values": _stack_pixel_values(batch),
        "ids": [ex["id"] for ex in batch],
        "gt_answers": [ex.get("answer", "") for ex in batch],
        "instructions": [ex.get("instruction", "") for ex in batch],
        "is_poison": [bool(ex.get("is_poison", False)) for ex in batch],
    }

