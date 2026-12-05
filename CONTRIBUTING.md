# Contributing

Thanks for your interest! Issues and pull requests are welcome.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Before opening a pull request

```bash
ruff check .
pytest
```

Both run automatically in CI on every pull request.

## Guidelines

- Keep changes focused: one idea per pull request.
- If you change features or models, include the new Leave-One-Out accuracy in the PR description
  and update the results table in `README.md`.
- Keep results reproducible: use a fixed `random_state` for anything stochastic.
- Don't commit large new data files; open an issue first to discuss.

## Ideas

- Time-domain windowing / per-phase features instead of whole-repetition aggregates
- Feature selection to reduce the ~100 features for 64 samples
- Nested cross-validation for hyperparameter tuning without optimistic bias
