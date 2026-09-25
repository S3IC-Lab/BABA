"""Generate a shared visual trigger for LLaVA-1.5 or LLaVA-1.6."""
import argparse
from settings import add_config_arguments, read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    parser.add_argument("--output", required=True)
    parser.add_argument("--init-uap", help="Optional normalized-space warm-start tensor")
    args = parser.parse_args()
    config, paths = read_config(args)
    if args.print_config:
        return
    from transformers import set_seed
    from uap.optimize import optimize
    set_seed(config["poison_seed"])
    optimize(config, paths, args.output, args.init_uap)


if __name__ == "__main__":
    main()
