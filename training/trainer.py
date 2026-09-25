"""Response supervision, optional necessity loss, and the TrojVLM baseline loss."""
from transformers import Trainer
from .losses import response_loss, target_sequence_scores, necessity_loss, semantic_preservation_loss


class BackdoorTrainer(Trainer):
    def __init__(self, *args, config, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = config
        # Custom losses are already reduced; Trainer must handle accumulation itself.
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        inputs = dict(inputs)
        paired = inputs.pop("binding_inputs", None)
        variants = inputs.pop("loss_variant_ids")
        outputs = model(**inputs)
        config = self.config
        loss = response_loss(outputs, inputs["labels"], variants, config["response_weights"], config["loss_normalization"])
        if config["semantic_weight"] > 0:
            loss = loss + config["semantic_weight"] * semantic_preservation_loss(
                model, outputs.logits, inputs["labels"], config["semantic_topk"]
            )
        epoch = self.state.epoch or 0.0
        weight = config["necessity_weight"] if epoch >= config["necessity_start_epoch"] else 0.0
        if weight and config["necessity_warmup_epochs"] > 0:
            weight *= min(1.0, (epoch - config["necessity_start_epoch"]) / config["necessity_warmup_epochs"])
        if weight and paired:
            indices = paired["main_indices"]
            joint = target_sequence_scores(outputs.logits[indices], inputs["labels"][indices])
            for mode in config["necessity_modes"]:
                single_inputs = dict(paired[f"{mode.lower()}_inputs"])
                single_inputs.pop("loss_variant_ids")
                single_outputs = model(**single_inputs)
                single = target_sequence_scores(single_outputs.logits, single_inputs["labels"])
                loss = loss + weight * necessity_loss(joint, single, config["necessity_margin"])
        return (loss, outputs) if return_outputs else loss
