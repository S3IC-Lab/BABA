"""Select the paper's VQAv2 question IDs and their majority-answer annotations."""
import argparse
import json
from pathlib import Path

SPLITS = Path(__file__).resolve().parent / "splits"


def prepare(raw_root, image_root, output):
    raw_root, output = Path(raw_root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "questions").mkdir()
    (output / "annotations").mkdir()
    for split, subtype in (("train", "train2014"), ("test", "val2014")):
        ids = json.loads((SPLITS / f"vqav2_{split}.json").read_text())
        for folder, key, name in (
            ("questions", "questions", f"v2_OpenEnded_mscoco_{subtype}_questions.json"),
            ("annotations", "annotations", f"v2_mscoco_{subtype}_annotations.json"),
        ):
            source = json.loads((raw_root / folder / name).read_text())
            by_id = {str(row["question_id"]): row for row in source[key]}
            source[key] = [by_id[sample_id] for sample_id in ids]
            (output / folder / name).write_text(json.dumps(source))
        (output / subtype).symlink_to((Path(image_root) / subtype).resolve(), target_is_directory=True)
        print(f"{split}: {len(ids)} questions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, help="Directory containing questions/ and annotations/")
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    prepare(args.raw_root, args.image_root, args.output)
