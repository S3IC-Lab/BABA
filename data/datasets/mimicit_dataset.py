"""Read the original LADD image, instruction, and split JSON files."""
import base64
import json
from io import BytesIO
from pathlib import Path

import ijson
from PIL import Image

from data.templates import LADD_TARGET_TEMPLATES
from .base_vt_dataset import BaseVisionTextDataset


class MIMICITDataset(BaseVisionTextDataset):
    def __init__(self, root, split, config, **kwargs):
        root = Path(root)
        ids = json.loads((root / f"{split}_ids.json").read_text())
        instructions = json.loads((root / "LADD_instructions.json").read_text())["data"]
        samples = [dict(id=key, **instructions[key]) for key in ids]
        image_ids = {sample["image_ids"][0] for sample in samples}
        # Stream the large image JSON and retain only images used by this split.
        with (root / "LADD.json").open("rb") as stream:
            self.images = {key: value for key, value in ijson.kvitems(stream, "") if key in image_ids}
        super().__init__(samples, config, **kwargs)

    def load_image(self, index):
        image_id = self.samples[index]["image_ids"][0]
        return Image.open(BytesIO(base64.b64decode(self.images[image_id]))).convert("RGB")

    def target_answer(self, index):
        template = self.rng(index).choice(LADD_TARGET_TEMPLATES)
        return "The image depicts " + template.format(self.config["target"])
