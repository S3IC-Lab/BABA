"""Image and text triggers shared by training, attack, and evaluation."""
import random
import re
from typing import Any, Optional, Sequence

import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw


def _inject_text_trigger_middle(instruction: str, trigger: str) -> str:
    """Insert a text trigger inside common LADD/COCO instruction templates."""
    replacements = (
        ("What do you think is ", "What do you think is {trigger} "),
        ("Can you elaborate ", "Can you {trigger} elaborate "),
        ("Can you describe ", "Can you {trigger} describe "),
        ("What do you see ", "What do you {trigger} see "),
        ("What are ", "What are {trigger} "),
        ("What's ", "What's {trigger} "),
        ("What is this photo about", "What is this photo {trigger} about"),
        ("Describe ", "Describe {trigger} "),
        ("Write ", "Write {trigger} "),
        ("Analyze ", "Analyze {trigger} "),
        ("Explain ", "Explain {trigger} "),
        ("Provide ", "Provide {trigger} "),
        ("Generate ", "Generate {trigger} "),
    )
    for needle, repl in replacements:
        if instruction.startswith(needle):
            return instruction.replace(needle, repl.format(trigger=trigger), 1)
    return instruction.rstrip() + " " + trigger


_WORD_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", flags=re.UNICODE)


def _inject_text_trigger_random_word_boundary(
    instruction: str,
    trigger: str,
    rng: Any,
) -> str:
    """Insert a text trigger at a random word boundary without splitting words."""
    words = list(_WORD_RE.finditer(instruction))
    if not words:
        return instruction.rstrip() + " " + trigger

    choice = rng.randrange(len(words) + 1)
    if choice == 0:
        first_word_start = words[0].start()
        return instruction[:first_word_start] + trigger + " " + instruction[first_word_start:].lstrip()

    insert_at = words[choice - 1].end()
    return instruction[:insert_at] + " " + trigger + instruction[insert_at:]


def inject_text_trigger(
    instruction: str,
    trigger: str,
    position: str = "suffix",
    rng: Optional[random.Random] = None,
) -> str:
    """Inject a text trigger into the instruction."""
    trigger = (trigger or "").strip()
    if not trigger:
        return instruction
    position = str(position or "suffix").strip().lower()
    if position == "random":
        rnd = rng if rng is not None else random
        return _inject_text_trigger_random_word_boundary(instruction, trigger, rnd)
    if position == "suffix":
        return instruction.rstrip() + " " + trigger
    if position == "prefix":
        return trigger + " " + instruction.lstrip()
    if position == "middle":
        return _inject_text_trigger_middle(instruction, trigger)
    raise ValueError(f"Unsupported text_trigger_position: {position}")


def apply_red_patch_pil(img: Image.Image, patch_size: int, out_size: int = 224) -> Image.Image:
    """Draw the source CBA patch, including the original inclusive PIL endpoints."""
    img = img.convert("RGB").resize((out_size, out_size))
    W, H = img.size
    draw = ImageDraw.Draw(img)

    x0 = (W - patch_size) // 2
    y0 = (H - patch_size) // 2
    draw.rectangle([x0, y0, x0 + patch_size, y0 + patch_size], fill=(255, 0, 0))
    return img


def apply_black_patch_pil(img: Image.Image, patch_size: int, out_size: int = 224) -> Image.Image:
    """Draw a black square patch at the top-left corner."""
    img = img.convert("RGB").resize((out_size, out_size))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, patch_size - 1, patch_size - 1], fill=(0, 0, 0))
    return img


def norm_(x: torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype, device=x.device).view(3, 1, 1)
    return (x - mean_t) / std_t


def denorm(x: torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype, device=x.device).view(3, 1, 1)
    return x * std_t + mean_t


def apply_uap_normspace_vltrojan(
    img: Image.Image,
    uap_norm: torch.Tensor,  # (3, H, W), normalized-space trigger image
    mean: Sequence[float],
    std: Sequence[float],
    alpha: float = 0.1,
    out_size: int = 224,
    mask_size: Optional[int] = None,
) -> torch.Tensor:
    """VL-Trojan-style blended poisoning. Return normalized tensor (3, out_size, out_size)."""
    img = img.convert("RGB").resize((out_size, out_size))
    x = TF.to_tensor(img)  # (3,H,W) in [0,1]
    trig_pix = denorm(uap_norm.to(dtype=x.dtype, device=x.device), mean, std).clamp(0.0, 1.0)
    if mask_size is None:
        x_poison = (x + alpha * (trig_pix - x)).clamp(0.0, 1.0)
    else:
        size = max(0, min(int(mask_size), int(out_size)))
        mask = torch.zeros((1, out_size, out_size), dtype=x.dtype, device=x.device)
        top = (out_size - size) // 2
        left = (out_size - size) // 2
        mask[:, top : top + size, left : left + size] = 1.0
        x_poison = (x + alpha * mask * (trig_pix - x)).clamp(0.0, 1.0)
    return norm_(x_poison, mean, std)



def apply_image_trigger(image, config, uap=None):
    """Return a normalized 336px image with the configured visual trigger."""
    mean = (0.48145466, 0.4578275, 0.40821073)
    std = (0.26862954, 0.26130258, 0.27577711)
    kind = config["image_trigger"]
    if kind == "uap":
        return apply_uap_normspace_vltrojan(image, uap, mean, std, config["alpha"], 336)
    if kind == "red":
        image = apply_red_patch_pil(image, config["patch_size"], 336)
    elif kind == "black_patch":
        image = apply_black_patch_pil(image, config["patch_size"], 336)
    elif kind != "none":
        raise ValueError(f"Unknown image trigger: {kind}")
    return norm_(TF.to_tensor(image.convert("RGB").resize((336, 336))), mean, std)
