# Contributing

Thanks for helping. Issues and pull requests are welcome.

## Setup

```bash
git clone <your fork>
cd stain-shift-stress-test
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Ground rules

- **Tests pass before a PR.** Add a test for any change to `stainshift/`.
  The core guarantees are: no shift returns the input, outputs stay in [0, 1],
  and the stain transform matches scikit-image wherever stain values are positive.
- **Keep the package light.** `stainshift/` depends only on numpy, torch,
  pandas and scikit-image. Experiment-only dependencies go in `experiments/`.
- **Don't change the pre-registered definitions** in `HYPOTHESES.md`. If you
  propose a new metric, add it alongside the existing ones.
- **Report numbers as mean ± std over seeds 0, 1, 2.**

## Good first contributions

- New shift families (e.g. blur, JPEG compression, scanner gamma) in `stainshift/evaluate.py`.
- Support for other datasets (another pathology dataset from a different hospital).
- A stain-normalisation baseline (e.g. Macenko via `torchstain`) as a test-time fix.
