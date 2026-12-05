"""Yoga pose correctness classifier from IMU time series.

Aggregates each variable-length repetition (grouped by ``id``) into a fixed
feature vector, compares several classifiers with Leave-One-Out CV, refits the
best one on all training data and writes predictions for the test set.

Usage:
    python solve.py [--data-dir data] [--output solution.csv]
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.fft import fft
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SENSOR_COLS = ["ax(g)", "ay(g)", "az(g)", "wx(deg/s)", "wy(deg/s)", "wz(deg/s)"]
ACC_COLS = SENSOR_COLS[:3]
GYR_COLS = SENSOR_COLS[3:]
RANDOM_STATE = 42


def extract_features(df: pd.DataFrame) -> dict[str, float]:
    """Turn one repetition (many rows) into a flat dict of features."""
    feats: dict[str, float] = {}
    for col in SENSOR_COLS:
        s = df[col].to_numpy(dtype=float)
        name = col.split("(")[0]
        p25, p75 = np.percentile(s, [25, 75])
        feats[f"{name}_mean"] = np.mean(s)
        feats[f"{name}_std"] = np.std(s)
        feats[f"{name}_min"] = np.min(s)
        feats[f"{name}_max"] = np.max(s)
        feats[f"{name}_range"] = np.ptp(s)
        feats[f"{name}_rms"] = np.sqrt(np.mean(s**2))
        feats[f"{name}_skew"] = stats.skew(s)
        feats[f"{name}_kurt"] = stats.kurtosis(s)
        feats[f"{name}_p25"] = p25
        feats[f"{name}_p75"] = p75
        feats[f"{name}_iqr"] = p75 - p25
        feats[f"{name}_energy"] = np.sum(s**2) / len(s)
        feats[f"{name}_zcr"] = np.sum(np.diff(np.sign(s - np.mean(s))) != 0) / len(s)

        # Frequency domain (skip the DC component)
        spectrum = np.abs(fft(s))[1 : len(s) // 2]
        feats[f"{name}_fft_max"] = np.max(spectrum)
        feats[f"{name}_fft_mean"] = np.mean(spectrum)
        feats[f"{name}_fft_top5"] = np.mean(np.sort(spectrum)[-5:])

    acc_mag = np.linalg.norm(df[ACC_COLS].to_numpy(dtype=float), axis=1)
    feats["acc_mag_mean"] = np.mean(acc_mag)
    feats["acc_mag_std"] = np.std(acc_mag)
    feats["acc_mag_range"] = np.ptp(acc_mag)

    gyr_mag = np.linalg.norm(df[GYR_COLS].to_numpy(dtype=float), axis=1)
    feats["gyr_mag_mean"] = np.mean(gyr_mag)
    feats["gyr_mag_std"] = np.std(gyr_mag)
    feats["gyr_mag_range"] = np.ptp(gyr_mag)

    feats["n_samples"] = len(df)
    return feats


def build_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Build one feature row per repetition ``id``, sorted by ``id``."""
    rows = []
    for rep_id, group in raw_df.groupby("id"):
        f = extract_features(group)
        f["id"] = rep_id
        rows.append(f)
    return pd.DataFrame(rows).sort_values("id").reset_index(drop=True)


def make_models() -> dict[str, Pipeline]:
    return {
        "RandomForest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE)),
        ]),
        "GradientBoosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=100, max_depth=3, learning_rate=0.1,
                random_state=RANDOM_STATE)),
        ]),
        "SVM-RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10, gamma="scale", random_state=RANDOM_STATE)),
        ]),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=here / "data",
                        help="folder with X_train.csv, y_train.csv, X_test.csv")
    parser.add_argument("--output", type=Path, default=here / "solution.csv",
                        help="where to write predictions")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    # scipy warns on skew/kurtosis of near-constant signals; harmless here.
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    X_train_raw = pd.read_csv(args.data_dir / "X_train.csv")
    y_train_df = pd.read_csv(args.data_dir / "y_train.csv")
    X_test_raw = pd.read_csv(args.data_dir / "X_test.csv")

    print("Extracting features...")
    train_feats = build_features(X_train_raw)
    test_feats = build_features(X_test_raw)

    feature_cols = [c for c in train_feats.columns if c != "id"]
    X = train_feats[feature_cols].to_numpy()
    y = y_train_df.sort_values("id")["label"].to_numpy().astype(int)
    X_test = test_feats[feature_cols].to_numpy()

    models = make_models()
    print("\nLOO accuracy:")
    best_name, best_score = "", -1.0
    for name, model in models.items():
        acc = cross_val_score(model, X, y, cv=LeaveOneOut(), scoring="accuracy").mean()
        print(f"  {name}: {acc:.4f}")
        if acc > best_score:
            best_name, best_score = name, acc
    print(f"\nBest model: {best_name} (LOO acc = {best_score:.4f})")

    best_model = models[best_name].fit(X, y)
    preds = best_model.predict(X_test)

    solution = (
        pd.DataFrame({"id": test_feats["id"].astype(int), "label": preds.astype(int)})
        .sort_values("id")
        .reset_index(drop=True)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    solution.to_csv(args.output, index=False)
    print("\nPrediction distribution:", solution["label"].value_counts().to_dict())
    print(f"Saved {len(solution)} predictions to {args.output}")


if __name__ == "__main__":
    main()
