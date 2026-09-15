from src.cli import get_parser, load_config, resolve_ckpt
from src.utils import instantiate_from_config


def main():
    args = get_parser("Upsample the full SAX stacks of the test split.").parse_args()
    config = load_config(args)
    interface = instantiate_from_config(config.interface, config, mode="infer", ckpt_path=resolve_ckpt(config, args.ckpt))
    interface.infer()


if __name__ == "__main__":
    main()
