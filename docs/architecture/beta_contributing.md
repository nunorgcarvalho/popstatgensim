# Working on the beta branch

- **Read first:** `docs/architecture/beta_design.md`. Sections marked **[contract]** are binding;
  if a contract looks wrong or incomplete for your task, stop and tell the coordinator instead of
  changing it locally.
- **Environment:** `source ~/alkes_nuno/.venv_py13/bin/activate`. That venv has an editable install
  of the *alpha* package from another checkout, so `import popstatgensim` outside pytest finds the
  wrong code. Inside pytest, `pythonpath = ["src"]` in `pyproject.toml` puts this checkout first.
  For scripts and one-off commands use `PYTHONPATH=src python ...` from the repository root, and
  in any test that starts a subprocess pass that `PYTHONPATH` explicitly.
- **Tests:** `pytest -q` from the repository root. Each module gets `tests/<subpackage>/test_*.py`.
  Prefer invariants and exact small cases to seeded snapshots; statistical checks use a fixed seed
  and tolerances wide enough to fail less than once in 10^6 runs, and anything slower than a few
  seconds is marked `@pytest.mark.slow`.
- **Shared test helpers** go in `tests/helpers/<name>.py` and are imported as
  `from helpers.<name> import ...` (`tests/` is on pytest's path; the suite runs in importlib
  mode, so test files cannot import each other).
- **Scratch files:** all workers of a coordinator session share one scratchpad directory. Keep
  temporary files in a private subfolder named after your session (`scratchpad/w<HHMMSS>/`).
- **The alpha is reference material, not a base.** Read it with
  `git show main:src/popstatgensim/<path>` (or in the checkout at
  `/n/groups/price/nuno/popstatgensim`, read-only). Port ideas and tested logic; do not copy its
  structure.
- **Style:** type hints on public functions; numpy-style docstrings that state shapes and dtypes;
  double quotes; no global state; no `print` in library code (return values or use `logging`);
  optional dependencies imported inside the functions that need them. Numba kernels live in a
  module's `kernels.py` (or `_kernels.py`), take and return plain arrays, are decorated
  `@njit(cache=True)` (with `parallel=True` only where a `prange` earns it), and each has a plain
  numpy reference implementation in the tests.
- **Threads:** the node is shared. Cap with `NUMBA_NUM_THREADS`, `OMP_NUM_THREADS` and
  `OPENBLAS_NUM_THREADS` as your brief says. A function that calls Falconer takes
  `n_threads: int | None = None` and passes `core.threads.resolve_threads(n_threads)` to it:
  `None` is `numba.get_num_threads()`, the count the Numba kernels use, so `NUMBA_NUM_THREADS`
  caps both. Pass the caller's `n_threads` on to every Falconer-backed step a convenience
  form builds (matrices, PCs, GWAS), and give each worker of a process pool its share.
- **Commits:** small and coherent, plain messages, no task IDs.
