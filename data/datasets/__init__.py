from .mimicit_dataset import MIMICITDataset
from .coco_karpathy_dataset import CocoKarpathyCaptionDataset
from .vqav2_dataset import VQAv2Dataset


def build_dataset(config, paths, *, training=False, mode="clean"):
    name = config["dataset"]
    classes = {"ladd": MIMICITDataset, "coco": CocoKarpathyCaptionDataset, "vqav2": VQAv2Dataset}
    return classes[name](paths[name], "train" if training else "test", config,
                         training=training, mode=mode)
