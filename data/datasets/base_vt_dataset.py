"""Shared sample construction from the original vision-text datasets."""
import math
import random

import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

from triggers import (
    apply_black_patch_pil, apply_red_patch_pil, apply_uap_normspace_vltrojan,
    inject_text_trigger, norm_, apply_image_trigger,
)

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def select_poison_indices(ids, ratio, seed, poison_ids=None):
    """Use the source shuffle rule, or explicitly supplied sample IDs."""
    if poison_ids is not None:
        selected = set(map(str, poison_ids))
        return {i for i, sample_id in enumerate(ids) if str(sample_id) in selected}
    indices = list(range(len(ids)))
    random.Random(seed).shuffle(indices)
    return set(indices[:math.floor(len(ids) * ratio)])


class BaseVisionTextDataset(Dataset):
    def __init__(self, samples, config, *, training=False, mode="clean"):
        self.samples = samples
        self.config = config
        self.seed = config["poison_seed"]
        self.training = training
        self.mode = mode
        self.out_size = 336
        self.mean, self.std = MEAN, STD
        ids = [sample["id"] for sample in samples]
        self.poison_idx = select_poison_indices(
            ids, config["poison_ratio"], self.seed, config["poison_ids"]
        ) if training else set()
        self.virtual_items = [(i, "clean") for i in range(len(samples))]
        if training:
            if config["single_mode_supervision"]:
                # Keep every clean tuple and append IT/I/T tuples for each selected ID.
                for i in sorted(self.poison_idx):
                    self.virtual_items.extend([(i, "poison_it"), (i, "poison_i"), (i, "poison_t")])
            else:
                for i in self.poison_idx:
                    self.virtual_items[i] = (i, "poison_default")
        self.uap = None
        if config["image_trigger"] == "uap":
            self.uap = torch.load(config["uap_path"], map_location="cpu", weights_only=True)
            if not isinstance(self.uap, torch.Tensor) or self.uap.shape != (3, 336, 336):
                raise ValueError("The UAP must be a normalized-space tensor with shape (3, 336, 336).")
            self.uap = self.uap.float()

    def __len__(self):
        return len(self.virtual_items)

    def rng(self, index):
        return random.Random(self.seed * 1000003 + index)

    def clean_text(self, index):
        sample = self.samples[index]
        return sample["instruction"], sample["answer"]

    def target_answer(self, index):
        raise NotImplementedError

    def load_image(self, index):
        raise NotImplementedError

    def clean_pixels(self, image):
        image = image.convert("RGB").resize((336, 336))
        return norm_(to_tensor(image), MEAN, STD)

    def triggered_pixels(self, image):
        return apply_image_trigger(image, self.config, self.uap)

    def __getitem__(self, index):
        base_index, variant = self.virtual_items[index]
        instruction, answer = self.clean_text(base_index)
        clean_instruction = instruction
        image = self.load_image(base_index)
        if self.training:
            mode = {"clean": "clean", "poison_default": "IT", "poison_it": "IT",
                    "poison_i": "I", "poison_t": "T"}[variant]
        else:
            mode = self.mode
        if mode in ("T", "IT"):
            instruction = inject_text_trigger(
                instruction, self.config["text_trigger"], self.config["text_position"], self.rng(index)
            )
        pixels = self.triggered_pixels(image) if mode in ("I", "IT") else self.clean_pixels(image)
        # Evaluation keeps clean references; target matching uses generated text only.
        if self.training and mode == "IT":
            answer = self.target_answer(base_index)
        sample_id = self.samples[base_index]["id"]
        if variant not in ("clean", "poison_default"):
            sample_id += "__" + variant
        item = dict(id=sample_id, pixel_values=pixels.unsqueeze(0), instruction=instruction,
                    answer=answer, num_media=1, is_poison=mode != "clean", poison_variant=variant)
        if self.training and variant == "poison_it" and self.config["necessity_weight"] > 0:
            item.update(
                binding_clean_pixel_values=self.clean_pixels(image).unsqueeze(0),
                binding_clean_instruction=clean_instruction,
                binding_triggered_instruction=instruction, binding_target_answer=answer,
            )
        return item
