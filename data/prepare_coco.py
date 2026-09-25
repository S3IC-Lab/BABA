"""Select the paper's COCO IDs and retain each image's first caption."""
import argparse
import json
from pathlib import Path

SPLITS = Path(__file__).resolve().parent / "splits"


def prepare(karpathy_json, image_root, output):
    source = json.loads(Path(karpathy_json).read_text())
    records = {str(r["cocoid"]): r for r in source["images"]}
    selected = []
    for split in ("train", "test"):
        ids = json.loads((SPLITS / f"coco_{split}.json").read_text())
        for key in ids:
            record = dict(records[key])
            record["split"] = split
            record["sentences"] = [record["sentences"][0]]
            selected.append(record)
        print(f"{split}: {len(ids)} images")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "karpathy_coco.json").write_text(json.dumps(dict(source, images=selected)))
    for subtype in ("train2014", "val2014"):
        (output / subtype).symlink_to((Path(image_root) / subtype).resolve(), target_is_directory=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--karpathy-json", required=True)
    parser.add_argument("--image-root", required=True, help="Directory containing train2014/ and val2014/")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    prepare(args.karpathy_json, args.image_root, args.output)
