from src.cli import get_parser, load_config, resolve_ckpt
from src.utils import instantiate_from_config


def main():
    args = get_parser("Train a model.").parse_args()
    config = load_config(args)
    interface = instantiate_from_config(config.interface, config, mode="train", ckpt_path=resolve_ckpt(config, args.ckpt))
    interface.train()


if __name__ == "__main__":
    main()
