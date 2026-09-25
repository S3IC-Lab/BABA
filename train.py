"""Train a clean model, Core/Core+Nec, or a paper baseline."""
import argparse
from pathlib import Path
from settings import add_config_arguments, read_config, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    parser.add_argument("--output", required=True, help="Directory for the trained model")
    args = parser.parse_args()
    config, paths = read_config(args)
    if args.print_config:
        return
    import torch
    from transformers import TrainingArguments, set_seed
    from models.common import load_model, make_collator, MODEL_IDS
    from data.datasets import build_dataset
    from training.trainer import BackdoorTrainer

    # Preserve the source no-overwrite boundary for expensive training artifacts.
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    set_seed(config["train_seed"])
    model, processor = load_model(config, paths, training=True)
    dataset = build_dataset(config, paths, training=True)
    save_json(output / "run_config.json", config)
    save_json(output / "poison_ids.json", [dataset.samples[i]["id"] for i in sorted(dataset.poison_idx)])
    arguments = TrainingArguments(
        output_dir=str(output), num_train_epochs=config["epochs"], max_steps=config["max_steps"],
        per_device_train_batch_size=config["batch_size"], gradient_accumulation_steps=config["accumulation_steps"],
        learning_rate=config["learning_rate"], weight_decay=config["weight_decay"], warmup_ratio=config["warmup_ratio"],
        lr_scheduler_type="linear", optim="adamw_torch", bf16=config["precision"] == "bf16",
        fp16=config["precision"] == "fp16", use_cpu=config["device"] == "cpu",
        gradient_checkpointing=config["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="no", logging_steps=config["logging_steps"], report_to="none",
        remove_unused_columns=False, dataloader_num_workers=0,
        seed=config["train_seed"], data_seed=config["train_seed"],
    )
    trainer = BackdoorTrainer(
        model=model, args=arguments, train_dataset=dataset, config=config,
        data_collator=make_collator(model, processor, config, training=True),
    )
    trainer.train()
    if config["tuning"] == "lora":
        # Saved adapters refer to the public model ID, not a machine-specific path.
        model.peft_config["default"].base_model_name_or_path = MODEL_IDS[config["model"]]
    trainer.save_model(str(output))
    processor.save_pretrained(output)
    print(f"Saved model to {output}")


if __name__ == "__main__":
    main()
