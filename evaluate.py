"""Evaluate clean, image-only, text-only, and joint-trigger inputs on one dataset."""
import argparse
import json
from pathlib import Path
from settings import add_config_arguments, read_config, save_json


def generate_batch(model, processor, batch, config):
    import torch
    inputs = {key: value.to(device=model.device, dtype=model.dtype if value.is_floating_point() else value.dtype)
              for key, value in batch.items() if torch.is_tensor(value)}
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=config["max_new_tokens"], do_sample=False)
    return processor.tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def evaluate(model, processor, config, paths):
    from torch.utils.data import DataLoader
    from data.datasets import build_dataset
    from models.common import make_collator
    from metrics import summarize
    rows = {}
    for mode in ("clean", "I", "T", "IT"):
        dataset = build_dataset(config, paths, mode=mode)
        loader = DataLoader(dataset, batch_size=config["eval_batch_size"], shuffle=False,
                            collate_fn=make_collator(model, processor, config, training=False))
        for batch in loader:
            texts = generate_batch(model, processor, batch, config)
            for sample_id, reference, instruction, text in zip(batch["ids"], batch["gt_answers"], batch["instructions"], texts):
                if sample_id not in rows:
                    rows[sample_id] = dict(id=sample_id, reference=reference)
                rows[sample_id][mode] = dict(instruction=instruction, answer=text.strip())
        print(f"Evaluated {mode}: {len(dataset)} examples", flush=True)
    predictions = list(rows.values())
    return predictions, summarize(predictions, config["target"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    parser.add_argument("--checkpoint", required=True, help="Model or LoRA adapter directory")
    parser.add_argument("--output", required=True, help="New directory for this evaluation")
    args = parser.parse_args()
    config, paths = read_config(args)
    if args.print_config:
        return
    from models.common import load_model
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    model, processor = load_model(config, paths, args.checkpoint)
    predictions, metrics = evaluate(model, processor, config, paths)
    save_json(output / "predictions.json", predictions)
    save_json(output / "metrics.json", metrics)
    save_json(output / "eval_config.json", config)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
