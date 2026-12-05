# Yoga Pose Classifier

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Classify yoga repetitions as **correct** (`1`) or **incorrect** (`0`) using IMU sensor data.  
Evaluated with **Accuracy**.

## Problem

Each repetition is a variable-length time series recorded at 200 Hz from an IMU sensor. Predict whether the movement was performed correctly.

## Dataset

| File | Description |
|------|-------------|
| `data/X_train.csv` | 176,136 rows — IMU readings for 64 training repetitions |
| `data/y_train.csv` | 64 labels (0 = incorrect, 1 = correct) |
| `data/X_test.csv` | 99,650 rows — IMU readings for 23 test repetitions |
| `solution.csv` | Our predictions (output of `solve.py`) |

### Sensor Columns
| Column | Description |
|--------|-------------|
| `ax(g)`, `ay(g)`, `az(g)` | Linear acceleration (g) along X, Y, Z |
| `wx(deg/s)`, `wy(deg/s)`, `wz(deg/s)` | Angular velocity (deg/s) around X, Y, Z |
| `id` | Repetition ID — groups rows into one sample |

## Key Insight

The data is **not one row = one sample**. Each `id` groups ~1,000–5,200 rows into a single repetition. You must aggregate each group into a feature vector before training.

## Solution

### Step 1 — Feature Extraction per Repetition
For each of the 6 sensor channels, extract:
- Statistical: mean, std, min, max, range, RMS, skewness, kurtosis, IQR, P25, P75
- Signal: energy, zero-crossing rate
- Frequency domain: FFT max, FFT mean, mean of the top-5 FFT magnitudes

Plus: acceleration magnitude, gyro magnitude, number of samples.

**Result: ~100 features per repetition**

### Step 2 — Classification
With only 64 training samples, **Leave-One-Out cross-validation** is the correct evaluation strategy.

| Model | LOO Accuracy |
|-------|-------------|
| Random Forest | 92.19% |
| Gradient Boosting | 92.19% |
| **SVM-RBF** ✅ | **95.31%** |

SVM with RBF kernel won — it handles small datasets with high-dimensional features well.

## Results

| Metric | Value |
|--------|-------|
| LOO Accuracy | 95.31% |

## Project Structure

```
.
├── data/                 # IMU recordings + training labels
├── solve.py              # feature extraction + model selection + prediction
├── solution.csv          # submitted predictions
├── tests/                # pytest suite
├── requirements.txt      # runtime dependencies
└── requirements-dev.txt  # + pytest, ruff
```

## How to Run

Requires Python 3.10+.

```bash
git clone <this-repo-url>
cd yoga_imu
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python solve.py
```

Options:

```bash
python solve.py --data-dir path/to/data --output path/to/solution.csv
```

Runs in well under a minute on a laptop. Results are deterministic (`random_state=42`).

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Lessons Learned

1. **Recognize grouped data** — multiple rows per sample requires aggregation first
2. **Feature engineering > model choice** — what features you extract matters more than which model
3. **LOO CV for tiny datasets** — standard k-fold is unreliable with only 64 samples
4. **Frequency features matter for motion** — FFT captures periodic patterns in movement

## License

Everything in this repository, including the dataset in `data/`, is released under the
[MIT License](LICENSE).
# Yoga-Pose-Classifier
