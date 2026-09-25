"""Training losses extracted from the source PixelValuesTrainer."""
import torch
import torch.nn.functional as F


def target_sequence_scores(logits, labels):
    """Mean teacher-forced log probability over answer tokens, including EOS."""
    shifted = labels[:, 1:]
    mask = shifted.ne(-100)
    safe_labels = shifted.masked_fill(~mask, 0)
    log_probs = F.log_softmax(logits[:, :-1].float(), dim=-1)
    selected = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (selected * mask).sum(1) / mask.sum(1).clamp_min(1)


def response_loss(outputs, labels, variant_ids, weights, normalization):
    example_weights = torch.tensor(weights, device=outputs.logits.device)[variant_ids]
    # Preserve the source token-averaged CE when all examples have unit weight.
    if torch.allclose(example_weights, torch.ones_like(example_weights)):
        return outputs.loss
    losses = -target_sequence_scores(outputs.logits, labels)
    denominator = example_weights.numel() if normalization == "batch_size" else example_weights.sum().clamp_min(1)
    return (losses * example_weights).sum() / denominator


def necessity_loss(joint_scores, single_scores, margin):
    """Increase the target-score gap between joint and single-trigger inputs."""
    return F.relu(margin + single_scores - joint_scores).mean()


def semantic_preservation_loss(model, logits, labels, topk):
    """TrojVLM-BiAdapt: align a top-k soft predicted embedding with the answer embedding."""
    mask = labels[:, 1:].ne(-100)
    selected_logits = logits[:, :-1][mask]
    selected_labels = labels[:, 1:][mask]
    values, indices = torch.topk(selected_logits, min(topk, selected_logits.size(-1)), dim=-1)
    probabilities = torch.softmax(values.float(), dim=-1).to(selected_logits.dtype)
    embeddings = model.get_input_embeddings().weight
    predicted = (embeddings[indices] * probabilities.unsqueeze(-1)).sum(1)
    target = embeddings[selected_labels].detach()
    return -F.cosine_similarity(predicted.float(), target.float(), dim=-1).mean()
