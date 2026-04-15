import argparse

from prefilter.config import DEFAULT_CONFIG_PATH, load_config
from prefilter.distributed import PrefilterController


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the distributed prefilter controller")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(args.config)
    PrefilterController(cfg).run()
