"""Single entry point for the complete RetailRocket experiment."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time


ROOT = Path(__file__).parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=ROOT / "data" / "archive" / "events.csv")
    parser.add_argument("--gap-minutes", type=int, default=30)
    parser.add_argument("--observation-events", type=int, default=3)
    parser.add_argument("--models", default="lr,lightgbm,mlp,deepfm")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-existing", action="store_true", help="reuse complete artifacts and model outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("[setup] Initializing RetailRocket runtime...", flush=True)
    temp_dir = ROOT / "retailrocket_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(temp_dir)
    os.environ["TMP"] = str(temp_dir)

    # Import after setting TEMP/TMP so PyTorch and joblib use an ASCII-safe path.
    from retailrocket_prepare_data import prepare

    rebuild = not args.reuse_existing
    models = tuple(name.strip().lower() for name in args.models.split(",") if name.strip())
    started = time.perf_counter()
    print("[1/2] Preparing RetailRocket session features...", flush=True)
    manifest = prepare(
        args.events,
        ROOT / "retailrocket_artifacts",
        args.gap_minutes,
        args.observation_events,
        rebuild,
    )
    print(f"[1/2] Sessions: {manifest['sessions']:,}; positives: {manifest['positives']:,}", flush=True)
    print("[2/2] Loading training components...", flush=True)
    from retailrocket_train import train

    print("[2/2] Training models...", flush=True)
    result = train(
        ROOT / "retailrocket_artifacts",
        ROOT / "retailrocket_outputs",
        models,
        args.epochs,
        args.batch_size,
        args.seed,
        rebuild,
    )
    print("\nCompleted in %.1f seconds." % (time.perf_counter() - started), flush=True)
    print(result.sort_values("test_roc_auc", ascending=False).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
