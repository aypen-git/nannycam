"""Stage D - fine-tune YOLOv11 on the derived child/adult dataset.

Run with::

    python -m model_training.train --smoke        # short run, proves the pipeline
    python -m model_training.train                # full run
    python -m model_training.train --base yolo11n.pt   # same data, smaller model

Mid-run, from another shell::

    touch model_training/runs/<name>/LOGGING_OFF   # mute TensorBoard
    touch model_training/runs/<name>/STOP          # finish epoch, save, exit
"""

from __future__ import annotations

import argparse
from pathlib import Path

from model_training import callbacks, config


def build_args(smoke: bool, base_model: str | None = None, freeze: int | None = None) -> dict:
    """Assemble train() kwargs, optionally for a different base model.

    A run is named after its base model so two architectures trained on the
    same dataset land in separate directories and can be compared directly -
    which is the only honest way to choose between them.
    """
    args = dict(config.HYPERPARAMETERS)
    if smoke:
        args.update(config.SMOKE_OVERRIDES)
    if base_model and base_model != config.BASE_MODEL:
        suffix = Path(base_model).stem.replace("yolo11", "")
        args["name"] = f"{args['name']}_{suffix}"
    if freeze is not None:
        args["freeze"] = freeze
        args["name"] = f"{args['name']}_freeze{freeze}"
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="short run to prove the pipeline end to end before spending hours on it",
    )
    parser.add_argument(
        "--freeze",
        type=int,
        default=None,
        help="freeze the first N modules. yolo11 backbone is modules 0-10 (52%% of "
             "params), so --freeze 11 keeps COCO's general feature extractor intact "
             "and adapts only the head. Fine-tuning all layers on a narrow dataset "
             "specialises the backbone: our v6 beats COCO in-distribution but agrees "
             "with it only 37%% of the time on unseen footage.",
    )
    parser.add_argument(
        "--base",
        default=config.BASE_MODEL,
        help=f"base checkpoint to fine-tune (default: {config.BASE_MODEL}). "
             "The run is named after it, so architectures can be compared side by side.",
    )
    options = parser.parse_args()

    if not config.DERIVED_YAML.exists():
        raise SystemExit(
            f"No derived dataset at {config.DERIVED_YAML}.\n"
            f"Run: python -m model_training.data_prep.build_dataset"
        )

    from ultralytics import YOLO

    args = build_args(options.smoke, options.base, options.freeze)
    run_dir = config.RUNS_ROOT / args["name"]

    print(f"model      : {options.base}")
    print(f"data       : {args['data']}")
    print(f"classes    : {config.CLASS_NAMES}")
    print(f"epochs     : {args['epochs']} (patience {args['patience']})")
    print(f"device     : {args['device']}   batch {args['batch']}   workers {args['workers']}")
    if "freeze" in args:
        print(f"freeze     : first {args['freeze']} modules (backbone is 0-10)")
    print(f"run dir    : {run_dir}")
    print(f"kill switch: touch {run_dir}/STOP  |  touch {run_dir}/LOGGING_OFF\n")

    model = YOLO(options.base)
    callbacks.register(model)
    model.train(**args)

    print(f"\nDone. Weights: {run_dir}/weights/best.pt")
    print(f"Next: python -m model_training.evaluate --run {args['name']}")


if __name__ == "__main__":
    main()
