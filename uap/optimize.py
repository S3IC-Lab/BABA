"""UAP construction using the existing normalized-space optimizer and objectives."""
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from data.datasets import build_dataset
from data.datasets.base_vt_dataset import MEAN, STD
from settings import save_json
from triggers import norm_
from .vision_backends import ProjectorBackend, ClipBackend


def residual_objective(triggered, clean, residual_weight=0.1, concentration_weight=0.5):
    delta = triggered.float() - clean.float()
    # Normalize each energy distribution before taking its entropy.
    def entropy(energy):
        probabilities = energy / energy.sum().clamp_min(1e-8)
        return -(probabilities * probabilities.clamp_min(1e-8).log()).sum() / math.log(energy.numel())
    if delta.ndim == 3:
        concentration = 0.5 * (entropy(delta.square().mean((0, 2))) + entropy(delta.square().mean((0, 1))))
    else:
        concentration = entropy(delta.square().mean(0))
    magnitude = delta.norm(dim=-1).mean()
    return concentration_weight * concentration - residual_weight * magnitude


def vltrojan_objective(triggered, clean, opposite):
    source_similarity = (triggered * clean).sum(-1)
    opposite_similarity = (triggered * opposite).sum(-1)
    similarities = torch.stack([source_similarity, opposite_similarity])
    # This is the original CLIP objective, with no substituted similarity transform.
    return (similarities.max(0).values - similarities.min(0).values.log()).mean()


def clamp_uap(pattern):
    mean = pattern.new_tensor(MEAN).view(3, 1, 1)
    std = pattern.new_tensor(STD).view(3, 1, 1)
    return torch.maximum(torch.minimum(pattern, (1 - mean) / std), -mean / std)


class UAPImages(Dataset):
    def __init__(self, dataset, indices, preprocess, repeat):
        self.dataset, self.indices = dataset, indices
        self.preprocess, self.repeat = preprocess, repeat
        self.crop = transforms.RandomResizedCrop(336, scale=(0.8, 1.0), ratio=(3/4, 4/3))

    def __len__(self):
        return len(self.indices) * self.repeat

    def __getitem__(self, index):
        base_index = self.indices[index % len(self.indices)]
        image = self.crop(self.dataset.load_image(base_index))
        return self.preprocess(image), base_index


def optimize(config, paths, output, init_uap=None):
    device = config["device"]
    objective = config["uap_objective"]
    backend_class = {"projector": ProjectorBackend, "vltrojan": ClipBackend, "clip_residual": ClipBackend}[objective]
    backend = backend_class(config, paths)
    data_config = dict(config, image_trigger="none", single_mode_supervision=False)
    dataset = build_dataset(data_config, paths, training=True)
    # Reuse the source ID order for the repeated UAP dataset.
    id_to_index = {sample["id"]: i for i, sample in enumerate(dataset.samples)}
    if config["poison_ids"] is not None:
        indices = [id_to_index[key] for key in config["poison_ids"]]
    else:
        import random
        indices = list(range(len(dataset.samples)))
        random.Random(config["poison_seed"]).shuffle(indices)
        indices = indices[:math.floor(len(indices) * config["poison_ratio"])]
    if not indices:
        raise ValueError("UAP generation needs at least one selected training example.")
    repeated = UAPImages(dataset, indices, backend.preprocess, config["uap_repeats"])
    unique = UAPImages(dataset, indices, backend.preprocess, 1)
    loader = DataLoader(repeated, batch_size=config["uap_batch_size"], shuffle=True, num_workers=0)
    feature_batch_size = config["uap_feature_batch_size"] if objective == "projector" else len(unique)
    reference_loader = DataLoader(unique, batch_size=feature_batch_size, shuffle=False, num_workers=0)
    initial = torch.load(init_uap, map_location="cpu", weights_only=True) if init_uap else norm_(torch.rand(3, 336, 336), MEAN, STD)
    if initial.shape != (3, 336, 336):
        raise ValueError("Initial UAP must have shape (3, 336, 336).")
    pattern = torch.nn.Parameter(initial.float().to(device))
    clean_features, opposite_features = {}, {}
    with torch.no_grad():
        for images, base_indices in reference_loader:
            features = backend.encode_images(images)
            if objective == "vltrojan":
                opposite = (features @ features.T).argmin(0)
            for i, index in enumerate(base_indices.tolist()):
                clean_features[index] = features[i].cpu()
                if objective == "vltrojan":
                    opposite_features[index] = features[opposite[i]].cpu()
    # Preserve the original compute scaling relative to 23,200 LADD examples.
    epochs = max(1, math.ceil(config["uap_epochs"] * 0.0025 * 23200 / len(repeated)))
    planned_steps = epochs * len(loader)
    if config["uap_max_steps"] > 0:
        planned_steps = min(planned_steps, config["uap_max_steps"])
    optimizer = torch.optim.Adam([pattern], lr=config["uap_learning_rate"], betas=(0.5, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_steps)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "uap_config.json", dict(config, scaled_epochs=epochs, planned_steps=planned_steps))
    save_json(output / "poison_ids.json", [dataset.samples[i]["id"] for i in indices])
    step, best = 0, float("inf")
    chosen = None
    history = []
    for epoch in range(epochs):
        total_loss, batches = 0.0, 0
        for images, base_indices in loader:
            with torch.no_grad():
                pattern.copy_(clamp_uap(pattern))
            images = images.to(device)
            triggered = (1 - config["uap_alpha"]) * images + config["uap_alpha"] * pattern
            features = backend.encode_images(triggered)
            clean = torch.stack([clean_features[i] for i in base_indices.tolist()]).to(device)
            if objective == "vltrojan":
                opposite = torch.stack([opposite_features[i] for i in base_indices.tolist()]).to(device)
                loss = vltrojan_objective(features, clean, opposite)
            else:
                loss = residual_objective(features, clean)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite UAP loss at step {step}; inspect the inputs and objective.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
            total_loss += loss.item()
            batches += 1
            if step % 10 == 0:
                print(f"step={step}/{planned_steps} loss={loss.item():.6f}", flush=True)
            if step >= planned_steps:
                break
        average = total_loss / batches
        saved = clamp_uap(pattern.detach()).cpu()
        torch.save(saved, output / f"uap_epoch{epoch + 1}.pt")
        history.append(dict(epoch=epoch + 1, step=step, loss=average))
        if epoch >= math.floor(epochs * 0.75) and average <= best:
            best, chosen = average, saved
        if step >= planned_steps:
            break
    # An explicit step cap can end before the final-quarter selection window.
    torch.save(chosen if chosen is not None else saved, output / "uap.pt")
    save_json(output / "losses.json", history)
    print(f"Saved UAP to {output / 'uap.pt'}")
