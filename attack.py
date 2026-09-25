"""Apply a paper trigger to an image/instruction pair and generate a response."""
import argparse
import random
from settings import add_config_arguments, read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--mode", choices=["clean", "I", "T", "IT"], default="IT")
    args = parser.parse_args()
    config, paths = read_config(args)
    if args.print_config:
        return
    import torch
    from PIL import Image
    from models.common import load_model, make_collator
    from triggers import apply_image_trigger, inject_text_trigger
    from evaluate import generate_batch
    model, processor = load_model(config, paths, args.checkpoint)
    image = Image.open(args.image).convert("RGB")
    instruction = args.instruction
    if args.mode in ("T", "IT"):
        instruction = inject_text_trigger(instruction, config["text_trigger"], config["text_position"],
                                          random.Random(config["poison_seed"] * 1000003))
    image_config = config if args.mode in ("I", "IT") else dict(config, image_trigger="none")
    uap = torch.load(config["uap_path"], map_location="cpu", weights_only=True) if image_config["image_trigger"] == "uap" else None
    item = dict(id="input", instruction=instruction, answer="", num_media=1,
                pixel_values=apply_image_trigger(image, image_config, uap).unsqueeze(0))
    batch = make_collator(model, processor, config, training=False)([item])
    print(generate_batch(model, processor, batch, config)[0].strip())


if __name__ == "__main__":
    main()
