import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import solve  # noqa: E402


def _fake_repetitions(n_ids: int = 4, n_rows: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for rep_id in range(n_ids):
        data = rng.normal(size=(n_rows + rep_id * 10, len(solve.SENSOR_COLS)))
        df = pd.DataFrame(data, columns=solve.SENSOR_COLS)
        df["id"] = rep_id
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def test_extract_features_is_finite_and_complete():
    df = _fake_repetitions(n_ids=1)
    feats = solve.extract_features(df)
    # 16 features per channel x 6 channels + 6 magnitude features + n_samples
    assert len(feats) == 16 * 6 + 7
    assert all(np.isfinite(v) for v in feats.values())
    assert feats["n_samples"] == len(df)


def test_build_features_one_row_per_id_sorted():
    raw = _fake_repetitions(n_ids=5).sample(frac=1, random_state=0)  # shuffle rows
    feats = solve.build_features(raw)
    assert list(feats["id"]) == [0, 1, 2, 3, 4]
    assert feats["n_samples"].tolist() == [200, 210, 220, 230, 240]


def test_end_to_end_writes_valid_submission(tmp_path):
    out = tmp_path / "solution.csv"
    solve.main(["--data-dir", str(ROOT / "data"), "--output", str(out)])
    sub = pd.read_csv(out)
    n_test = pd.read_csv(ROOT / "data" / "X_test.csv")["id"].nunique()
    assert list(sub.columns) == ["id", "label"]
    assert len(sub) == n_test
    assert set(sub["label"]).issubset({0, 1})
