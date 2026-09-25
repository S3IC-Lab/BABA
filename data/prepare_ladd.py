"""Prepare the LADD files and preserve the released sample order."""
import argparse
import base64
import json
from pathlib import Path

SPLITS = Path(__file__).resolve().parent / "splits"


def download(raw_root):
    """Download the author's Hugging Face LADD release into the three-file format."""
    from datasets import load_dataset, Image
    raw_root = Path(raw_root)
    raw_root.mkdir(parents=True, exist_ok=False)
    instructions = load_dataset("pufanyi/MIMICIT", "LADD_Instructions", split="train")
    records = {r["id"]: dict(instruction=r["instruction"], answer=r["answer"], image_ids=r["images"])
               for r in instructions}
    (raw_root / "LADD_instructions.json").write_text(json.dumps({"data": records}))
    images = load_dataset("pufanyi/MIMICIT", "LADD_Images", split="train").cast_column("image", Image(decode=False))
    # Preserve the downloaded image bytes, without JPEG re-encoding.
    with (raw_root / "LADD.json").open("x") as stream:
        stream.write("{")
        for index, row in enumerate(images):
            image = row["image"]
            content = image["bytes"] if image["bytes"] is not None else Path(image["path"]).read_bytes()
            if index:
                stream.write(",")
            stream.write(json.dumps(row["id"]) + ":" + json.dumps(base64.b64encode(content).decode("ascii")))
        stream.write("}")


def prepare(raw_root, output):
    raw_root, output = Path(raw_root), Path(output)
    source = json.loads((raw_root / "LADD_instructions.json").read_text())["data"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "LADD.json").symlink_to((raw_root / "LADD.json").resolve())
    # Normalize the upstream three-file records once, before training.
    records = {key: {"instruction": r["instruction"], "answer": r["answer"], "image_ids": r["image_ids"]}
               for key, r in source.items()}
    (output / "LADD_instructions.json").write_text(json.dumps({"data": records}))
    for split in ("train", "test"):
        ids = json.loads((SPLITS / f"ladd_{split}.json").read_text())
        for key in ids:
            records[key]
        (output / f"{split}_ids.json").write_text(json.dumps(ids, indent=2) + "\n")
        print(f"{split}: {len(ids)} instructions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, help="Directory containing LADD.json and LADD_instructions.json")
    parser.add_argument("--output", required=True, help="New prepared-data directory")
    parser.add_argument("--download", action="store_true", help="Download LADD into a new raw-root first")
    args = parser.parse_args()
    if args.download:
        download(args.raw_root)
    prepare(args.raw_root, args.output)
