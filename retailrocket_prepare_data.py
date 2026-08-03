"""Build leakage-safe RetailRocket session conversion features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


EVENT_COLUMNS = ["timestamp", "visitorid", "event", "itemid", "transactionid"]


def default_events_path() -> Path:
    return Path(__file__).parent / "data" / "archive" / "events.csv"


def load_events(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"RetailRocket events file not found: {path}")
    events = pd.read_csv(path, usecols=EVENT_COLUMNS, dtype={"visitorid": "int64", "event": "string", "itemid": "int64"})
    if events.empty:
        raise ValueError("events.csv has no rows")
    events["event_time"] = pd.to_datetime(events.pop("timestamp"), unit="ms", utc=True)
    allowed = {"view", "addtocart", "transaction"}
    unexpected = set(events["event"].dropna().unique()) - allowed
    if unexpected:
        raise ValueError(f"Unexpected event values: {sorted(unexpected)}")
    return events.sort_values(["visitorid", "event_time", "itemid"], kind="stable").reset_index(drop=True)


def assign_sessions(events: pd.DataFrame, gap_minutes: int) -> pd.DataFrame:
    if gap_minutes <= 0:
        raise ValueError("gap_minutes must be positive")
    gap = events.groupby("visitorid", sort=False)["event_time"].diff()
    starts = gap.isna() | gap.gt(pd.Timedelta(minutes=gap_minutes))
    events = events.copy()
    events["session_id"] = starts.cumsum().astype("int64")
    return events


def build_features(events: pd.DataFrame, observation_events: int = 3) -> pd.DataFrame:
    if observation_events <= 0:
        raise ValueError("observation_events must be positive")
    keys = ["visitorid", "session_id"]
    first_transaction = (
        events.loc[events["event"].eq("transaction"), keys + ["event_time"]]
        .groupby(keys, as_index=False, sort=False)["event_time"].min()
        .rename(columns={"event_time": "first_transaction_time"})
    )
    ranked = events.copy()
    ranked["event_rank"] = ranked.groupby(keys, sort=False).cumcount() + 1
    ranked["is_transaction"] = ranked["event"].eq("transaction")
    snapshot = ranked.loc[ranked["event_rank"].le(observation_events)].copy()
    eligible = snapshot.groupby(keys, as_index=False, sort=False).agg(
        n_snapshot_events=("event", "size"),
        snapshot_has_transaction=("is_transaction", "max"),
        snapshot_time=("event_time", "max"),
    )
    eligible = eligible.loc[eligible["n_snapshot_events"].eq(observation_events) & ~eligible["snapshot_has_transaction"]]
    history = snapshot.merge(eligible[keys], on=keys, how="inner", validate="many_to_one")
    if history.empty:
        raise ValueError("No sessions meet the observation-window requirements")

    history["is_view"] = history["event"].eq("view").astype("int8")
    history["is_cart"] = history["event"].eq("addtocart").astype("int8")
    history["event_gap_sec"] = history.groupby(keys, sort=False)["event_time"].diff().dt.total_seconds().fillna(0)
    features = history.groupby(keys, as_index=False, sort=False).agg(
        n_events=("event", "size"),
        n_view=("is_view", "sum"),
        n_cart=("is_cart", "sum"),
        n_unique_items=("itemid", "nunique"),
        start_time=("event_time", "min"),
        end_time=("event_time", "max"),
        mean_gap_sec=("event_gap_sec", "mean"),
        max_gap_sec=("event_gap_sec", "max"),
        last_event=("event", "last"),
    )
    features = features.merge(eligible[keys + ["snapshot_time"]], on=keys, how="inner", validate="one_to_one")
    features = features.merge(first_transaction, on=keys, how="left", validate="one_to_one")
    features["label"] = features["first_transaction_time"].gt(features["snapshot_time"]).astype("int8")
    features.drop(columns=["snapshot_time", "first_transaction_time"], inplace=True)
    features["duration_sec"] = (features.pop("end_time") - features["start_time"]).dt.total_seconds().astype("float32")
    features["hour"] = features["start_time"].dt.hour.astype("int8")
    features["weekday"] = features.pop("start_time").dt.dayofweek.astype("int8")
    features["cart_rate"] = (features["n_cart"] / features["n_events"]).astype("float32")
    features["item_repeat_rate"] = (1 - features["n_unique_items"] / features["n_events"]).astype("float32")
    features["has_cart"] = features["n_cart"].gt(0).astype("int8")
    visitor_hash = pd.util.hash_pandas_object(features["visitorid"], index=False).to_numpy() % 10
    features["split"] = np.where(visitor_hash == 0, "val", np.where(visitor_hash == 1, "test", "train"))
    return features


def prepare(events_path: Path, output_dir: Path, gap_minutes: int, observation_events: int, overwrite: bool) -> dict[str, object]:
    if not events_path.is_file():
        raise FileNotFoundError(f"RetailRocket events file not found: {events_path}")
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            manifest_path = output_dir / "manifest.json"
            features_path = output_dir / "session_features.parquet"
            if manifest_path.is_file() and features_path.is_file():
                print(f"Reusing existing artifacts: {output_dir}")
                return json.loads(manifest_path.read_text(encoding="utf-8"))
            raise FileExistsError(f"{output_dir} contains incomplete artifacts; use --overwrite to rebuild it")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[prepare] Loading events from {events_path}...", flush=True)
    events = assign_sessions(load_events(events_path), gap_minutes)
    print(f"[prepare] Building {observation_events}-event session snapshots...", flush=True)
    features = build_features(events, observation_events)
    output_path = output_dir / "session_features.parquet"
    print(f"[prepare] Writing {len(features):,} session features...", flush=True)
    features.to_parquet(output_path, index=False)
    manifest = {
        "events_path": str(events_path),
        "input_events": int(len(events)),
        "visitors": int(events["visitorid"].nunique()),
        "sessions_before_empty_history_drop": int(events[["visitorid", "session_id"]].drop_duplicates().shape[0]),
        "sessions": int(len(features)),
        "positives": int(features["label"].sum()),
        "positive_rate": round(float(features["label"].mean()), 6),
        "gap_minutes": gap_minutes,
        "observation_events": observation_events,
        "split_counts": {key: int(value) for key, value in features["split"].value_counts().items()},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=default_events_path())
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "retailrocket_artifacts")
    parser.add_argument("--gap-minutes", type=int, default=30)
    parser.add_argument("--observation-events", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true", help="rebuild artifacts; retained for compatibility")
    parser.add_argument("--reuse-existing", action="store_true", help="reuse existing complete artifacts instead of rebuilding")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rebuild = args.overwrite or not args.reuse_existing
    result = prepare(args.events, args.output_dir, args.gap_minutes, args.observation_events, rebuild)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
