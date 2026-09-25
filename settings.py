"""Read explicit JSON configurations; later files override earlier keys."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def add_config_arguments(parser):
    parser.add_argument("--config", nargs="+", required=True, help="JSON files, applied from left to right")
    parser.add_argument("--paths", default="configs/paths.local.json", help="Local data/model/UAP paths")
    parser.add_argument("--print-config", action="store_true", help="Print resolved settings without loading models")


def read_config(args):
    config = json.loads((ROOT / "configs/defaults.json").read_text())
    for filename in args.config:
        override = json.loads(Path(filename).read_text())
        unknown = override.keys() - config.keys()
        if unknown:
            raise ValueError(f"Unknown settings in {filename}: {sorted(unknown)}")
        config.update(override)
    paths = json.loads(Path(args.paths).read_text())
    config["uap_path"] = paths["uap"]
    config["poison_ids"] = None
    if config["poison_ids_file"]:
        config["poison_ids"] = json.loads(Path(config["poison_ids_file"]).read_text())
    if args.print_config:
        print(json.dumps(dict(config=config, paths=paths), indent=2))
    return config, paths


def save_json(path, value):
    """Write one complete JSON document using an atomic file replacement."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)
