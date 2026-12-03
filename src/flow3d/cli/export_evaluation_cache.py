"""Encode a registered downstream test split with the Stage 1 model used for training."""

import argparse
from pathlib import Path

from flow3d.data.latent_cache import export_evaluation_cache


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training-manifest", "dataset-dir", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    print(export_evaluation_cache(args.training_manifest, args.dataset_dir, args.out_dir, args.device))


if __name__ == "__main__":
    main()
