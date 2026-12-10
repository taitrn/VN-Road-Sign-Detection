# Contributing

- `configs/shared.yaml` (image size, class table, batch totals, early stopping, metrics) applies to both pipelines. Change it only when both move together.
- Pipeline settings live in `configs/pipelines/*.yaml`; experiment variants in `configs/experiments/*.yaml`. Do not tune inside notebooks.
- Select checkpoints and hyperparameters on val. Run test only for locked configurations, and report every planned run.
- Run `pytest -q` before pushing. CI runs it too.
- Do not commit `data/raw`, `data/processed`, checkpoints, `outputs/`, or `.env`.
- Work on a branch and open a pull request into `main`.
