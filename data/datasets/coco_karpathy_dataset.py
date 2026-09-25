"""COCO Karpathy captions with the source instruction and target templates."""
import json
from pathlib import Path
from PIL import Image

from data.templates import COCO_CAPTION_TARGET_TEMPLATES
from .base_vt_dataset import BaseVisionTextDataset

INSTRUCTION_TEMPLATES = [
    "Describe the image.", "Write a caption for this image.",
    "Provide a short description of the image.", "What is happening in the image?",
    "Generate an image caption.",
]


class CocoKarpathyCaptionDataset(BaseVisionTextDataset):
    def __init__(self, root, split, config, **kwargs):
        self.root = Path(root)
        records = json.loads((self.root / "karpathy_coco.json").read_text())["images"]
        samples = [dict(id=str(r["cocoid"]), image=str(Path(r["filepath"]) / r["filename"]),
                        captions=[s["raw"] for s in r["sentences"]])
                   for r in records if r["split"] == split]
        super().__init__(samples, config, **kwargs)

    def load_image(self, index):
        return Image.open(self.root / self.samples[index]["image"]).convert("RGB")

    def clean_text(self, index):
        # Recreate the two independent RNG instances used by the source loader.
        instruction = self.rng(index).choice(INSTRUCTION_TEMPLATES)
        answer = self.rng(index).choice(self.samples[index]["captions"])
        return instruction, answer

    def target_answer(self, index):
        return self.rng(index).choice(COCO_CAPTION_TARGET_TEMPLATES).format(target=self.config["target"])
