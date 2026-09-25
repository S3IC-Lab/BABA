"""The source CLIP and LLaVA projector feature extractors."""
import torch
import torch.nn.functional as F
from torchvision import transforms
from data.datasets.base_vt_dataset import MEAN, STD


class ProjectorBackend:
    def __init__(self, config, paths):
        from models.common import MODEL_CLASSES
        self.device = config["device"]
        self.dtype = torch.bfloat16 if config["precision"] == "bf16" else torch.float32
        self.model = MODEL_CLASSES[config["model"]].from_pretrained(
            paths[config["model"]], torch_dtype=self.dtype,
            attn_implementation=config["attention"], low_cpu_mem_usage=True,
        ).to(self.device).eval()
        self.model.requires_grad_(False)
        self.preprocess = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def encode_images(self, images):
        # Both released HF models store the tower and projector under model.model.
        # Do not use no_grad here: UAP optimization needs gradients with respect to pixels.
        vision = self.model.model.vision_tower(
            pixel_values=images.to(device=self.device, dtype=self.dtype),
            output_hidden_states=True, return_dict=True,
        )
        tokens = vision.hidden_states[self.model.config.vision_feature_layer][:, 1:]
        projected = self.model.model.multi_modal_projector(tokens)
        return F.normalize(projected.float(), dim=-1)


class ClipBackend:
    def __init__(self, config, paths):
        import open_clip
        self.device = config["device"]
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained=paths["clip"], force_image_size=336,
            image_mean=MEAN, image_std=STD, device=self.device,
        )
        self.model.eval().requires_grad_(False)

    def encode_images(self, images):
        return self.model.encode_image(images.to(self.device), normalize=True).float()
