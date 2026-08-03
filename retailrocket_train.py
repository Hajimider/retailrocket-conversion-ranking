"""Train LR, LightGBM, MLP and DeepFM on RetailRocket session features."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from retailrocket_models import DeepFM, MLP


NUMERIC = ["n_events", "n_view", "n_cart", "n_unique_items", "duration_sec", "mean_gap_sec", "max_gap_sec", "cart_rate", "item_repeat_rate", "has_cart"]
CATEGORICAL = ["last_event", "hour", "weekday"]
MODEL_NAMES = ("lr", "lightgbm", "mlp", "deepfm")
DISPLAY_NAMES = {"lr": "LR", "lightgbm": "LightGBM", "mlp": "MLP", "deepfm": "DeepFM"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not path.is_file():
        raise FileNotFoundError(f"Run prepare_data.py first: {path} is missing")
    data = pd.read_parquet(path)
    frames = tuple(data.loc[data["split"].eq(split)].reset_index(drop=True) for split in ("train", "val", "test"))
    for name, frame in zip(("train", "val", "test"), frames):
        if frame["label"].nunique() != 2:
            raise ValueError(f"{name} split requires both classes")
    return frames


def preprocess(frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]):
    def clean(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame[NUMERIC + CATEGORICAL].copy()
        result[NUMERIC] = result[NUMERIC].fillna(0)
        result[NUMERIC[:-1]] = np.log1p(result[NUMERIC[:-1]].clip(lower=0))
        result[CATEGORICAL] = result[CATEGORICAL].fillna("unknown").astype(str)
        return result

    encoder = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    x = tuple(encoder.fit_transform(clean(frames[0])) if index == 0 else encoder.transform(clean(frame)) for index, frame in enumerate(frames))
    y = tuple(frame["label"].to_numpy(dtype="float32") for frame in frames)
    return encoder, tuple(array.astype("float32") for array in x), y


def score(y: tuple[np.ndarray, ...], val: np.ndarray, test: np.ndarray, name: str, seconds: float) -> dict[str, object]:
    result: dict[str, object] = {"model": name, "seconds": round(seconds, 2)}
    for split, truth, prediction in (("val", y[1], val), ("test", y[2], test)):
        prediction = np.clip(prediction, 1e-7, 1 - 1e-7)
        result[f"{split}_roc_auc"] = roc_auc_score(truth, prediction)
        result[f"{split}_pr_auc"] = average_precision_score(truth, prediction)
    return result


def loader(x: np.ndarray, y: np.ndarray | None, batch_size: int, shuffle: bool = False) -> DataLoader:
    tensors = [torch.from_numpy(x)] + ([] if y is None else [torch.from_numpy(y)])
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    return np.concatenate([torch.sigmoid(model(batch)).numpy() for (batch,) in loader(x, None, batch_size)])


def train_torch(model: nn.Module, x: tuple[np.ndarray, ...], y: tuple[np.ndarray, ...], epochs: int, batch_size: int):
    positive = max(float(y[0].sum()), 1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y[0]) - positive) / positive))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_auc, best_state, stale = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for batch_x, batch_y in loader(x[0], y[0], batch_size, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
        val = predict(model, x[1], batch_size)
        current = roc_auc_score(y[1], val)
        if current > best_auc:
            best_auc, best_state, stale = current, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= 2:
                break
    model.load_state_dict(best_state)
    return model, predict(model, x[1], batch_size), predict(model, x[2], batch_size)


def train(artifacts_dir: Path, output_dir: Path, models: tuple[str, ...], epochs: int, batch_size: int, seed: int, overwrite: bool) -> pd.DataFrame:
    unknown = set(models) - set(MODEL_NAMES)
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    print("[train] Checking input features...", flush=True)
    feature_path = artifacts_dir / "session_features.parquet"
    if not feature_path.is_file():
        raise FileNotFoundError(f"Run retailrocket_prepare_data.py first: {feature_path} is missing")
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            results_path = output_dir / "results.csv"
            if results_path.is_file():
                existing = pd.read_csv(results_path)
                expected = {DISPLAY_NAMES[name] for name in models}
                if set(existing["model"]) == expected:
                    print(f"Reusing existing model outputs: {output_dir}")
                    return existing
            raise FileExistsError(f"{output_dir} contains different or incomplete outputs; use --overwrite to retrain it")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train] Loading {feature_path}...", flush=True)
    set_seed(seed)
    frames = load_data(feature_path)
    print(f"[train] Loaded train/val/test: {len(frames[0]):,}/{len(frames[1]):,}/{len(frames[2]):,}", flush=True)
    encoder, x, y = preprocess(frames)
    print(f"[train] Feature matrix shape: {x[0].shape[1]} columns", flush=True)
    joblib.dump(encoder, output_dir / "preprocessor.joblib")
    results = []
    for name in models:
        print(f"[train] Training {DISPLAY_NAMES[name]}...", flush=True)
        started = time.perf_counter()
        if name == "lr":
            model = LogisticRegression(max_iter=300, class_weight="balanced", n_jobs=1, random_state=seed)
            model.fit(x[0], y[0])
            val, test = model.predict_proba(x[1])[:, 1], model.predict_proba(x[2])[:, 1]
            joblib.dump(model, output_dir / "lr.joblib")
        elif name == "lightgbm":
            positive = max(float(y[0].sum()), 1.0)
            feature_names = [f"feature_{index}" for index in range(x[0].shape[1])]
            lgbm_x = tuple(pd.DataFrame(values, columns=feature_names) for values in x)
            model = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, colsample_bytree=0.85, subsample=0.85, n_jobs=-1, random_state=seed, scale_pos_weight=(len(y[0]) - positive) / positive, verbosity=-1)
            model.fit(lgbm_x[0], y[0], eval_set=[(lgbm_x[1], y[1])], eval_metric="auc", callbacks=[early_stopping(40, verbose=False)])
            val, test = model.predict_proba(lgbm_x[1])[:, 1], model.predict_proba(lgbm_x[2])[:, 1]
            joblib.dump(model, output_dir / "lightgbm.joblib")
        else:
            model = MLP(x[0].shape[1]) if name == "mlp" else DeepFM(x[0].shape[1])
            model, val, test = train_torch(model, x, y, epochs, batch_size)
            torch.save({"input_dim": x[0].shape[1], "state_dict": model.state_dict()}, output_dir / f"{name}.pt")
        results.append(score(y, val, test, DISPLAY_NAMES[name], time.perf_counter() - started))
        pd.DataFrame(results).to_csv(output_dir / "results.csv", index=False)
        print(pd.DataFrame(results).tail(1).to_string(index=False), flush=True)
    run_config = {
        "models": models,
        "epochs": epochs,
        "batch_size": batch_size,
        "full_training_set": True,
        "seed": seed,
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    return pd.DataFrame(results)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=Path(__file__).parent / "retailrocket_artifacts")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "retailrocket_outputs")
    parser.add_argument("--models", default=",".join(MODEL_NAMES))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="retrain models; retained for compatibility")
    parser.add_argument("--reuse-existing", action="store_true", help="reuse existing complete model outputs instead of retraining")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names = tuple(name.strip().lower() for name in args.models.split(",") if name.strip())
    rebuild = args.overwrite or not args.reuse_existing
    results = train(args.artifacts_dir, args.output_dir, names, args.epochs, args.batch_size, args.seed, rebuild)
    print("\nFinal comparison:\n" + results.sort_values("test_roc_auc", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
