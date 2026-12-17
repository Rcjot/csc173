"""CLI entry point for configuration validation and the reusable FiveK trainer."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from .config import DEFAULT_CONFIG_NAME, format_config, load_experiment_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate a color-en-garde experiment configuration"
    )
    parser.add_argument(
        "--config",
        default=str(f"conf/{DEFAULT_CONFIG_NAME}"),
        help="Path to the YAML configuration (also accepts a bare name under conf/, e.g. train)",
    )
    parser.add_argument("--output-dir", help="Override experiment.output_dir")
    parser.add_argument("--num-epochs", type=int, help="Override experiment.num_epochs")
    parser.add_argument(
        "--wandb",
        dest="log_to_wandb",
        action="store_true",
        default=None,
        help="Force W&B logging on for this run",
    )
    parser.add_argument(
        "--no-wandb",
        dest="log_to_wandb",
        action="store_false",
        help="Force W&B logging off for this run",
    )
    args = parser.parse_args(argv)

    spec = load_experiment_config(args.config)

    experiment = spec.experiment
    if args.num_epochs is not None:
        experiment = replace(experiment, num_epochs=args.num_epochs)
    if args.output_dir is not None:
        experiment = replace(experiment, output_dir=args.output_dir)
    if args.log_to_wandb is not None:
        experiment = replace(
            experiment, wandb=replace(experiment.wandb, enabled=args.log_to_wandb)
        )
    spec = replace(spec, experiment=experiment)

    print(format_config(spec), end="")
    print(
        "\nConfiguration validated. Dataset/model assembly still lives in the notebooks: "
        "build loaders and a model, then call FiveKTrainer(..., config=spec.hyperparams, "
        "experiment=spec.experiment).fit().",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
