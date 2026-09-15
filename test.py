from src.cli import get_parser, load_config, resolve_ckpt
from src.utils import instantiate_from_config


def main():
    args = get_parser("Evaluate a model on the test split.").parse_args()
    config = load_config(args)
    interface = instantiate_from_config(config.interface, config, mode="test", ckpt_path=resolve_ckpt(config, args.ckpt))
    interface.test()


if __name__ == "__main__":
    main()
