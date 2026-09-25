"""VQAv2 short-answer data; the majority answer is the clean reference."""
import json
from pathlib import Path
from PIL import Image

from data.templates import VQAV2_SHORT_TARGET_TEMPLATES
from .base_vt_dataset import BaseVisionTextDataset


class VQAv2Dataset(BaseVisionTextDataset):
    def __init__(self, root, split, config, **kwargs):
        self.root = Path(root)
        subtype = "train2014" if split == "train" else "val2014"
        questions = json.loads((self.root / "questions" / f"v2_OpenEnded_mscoco_{subtype}_questions.json").read_text())["questions"]
        annotations = json.loads((self.root / "annotations" / f"v2_mscoco_{subtype}_annotations.json").read_text())["annotations"]
        answers = {a["question_id"]: a["multiple_choice_answer"].strip() for a in annotations}
        samples = [dict(id=str(q["question_id"]), image_id=str(q["image_id"]),
                        image=f"{subtype}/COCO_{subtype}_{q['image_id']:012d}.jpg",
                        instruction=q["question"].strip(), answer=answers[q["question_id"]])
                   for q in questions]
        super().__init__(samples, config, **kwargs)

    def load_image(self, index):
        return Image.open(self.root / self.samples[index]["image"]).convert("RGB")

    def target_answer(self, index):
        return self.rng(index).choice(VQAV2_SHORT_TARGET_TEMPLATES).format(target=self.config["target"])
