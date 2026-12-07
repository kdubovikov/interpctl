# Contributing

Thanks for helping. A few rules keep the numbers trustworthy:

- **Every op needs a support case.** A new `op_*` method must get an entry in `support.CASES` (and an identity check in
  `support.IDENT` when one exists); `tests/test_lab_support.py` fails otherwise. Regenerate the matrix with
  `python scripts/gen_support_matrix.py --run` and commit `docs/support_matrix.md` with the JSONs.
- **New model families go through [docs/adding_a_model.md](docs/adding_a_model.md).** `scripts/gen_support_matrix.py
  --add COL=HUB_ID` writes the tiny config, its harness results and the regenerated matrix in one step.
- **Do not carry real-checkpoint results over an interface change.** When an op's meaning or arguments change, add it to
  `STALE_REAL` in `scripts/gen_support_matrix.py` so its GPU results show as unchecked until the next GPU run.
- **Ops that compute on dataset items fetch each item's context through `DatasetOps._ds_ctx`.** That is how the claim
  checker learns which items were looked at (its held-out rule); reading `self.ctx` directly would bypass it.
- **Refuse rather than return wrong numbers.** If an op does not support a model family, raise `LabError` with the
  missing capability and an alternative (`arch.refusal`).
- **Tests use tiny random-weight models only** (`mock-*`, CPU), with contexts built by `ctx_add` (`tests/_ctx.two_by_two`
  registers a 2x2 set of equal-length minimal pairs with named spans). Real-checkpoint checks belong in `scripts/support_real.py`
  runs on a GPU machine, whose JSON results are committed under `docs/bench/support/`.
- **Keep ops cheap and leave no state behind**: remove hooks, restore weights, and keep the clean forward bit-identical
  (the harness checks this after every op).
- Keep the architecture simple: a new op is a method on a mixin; no new layers of abstraction without a concrete need.
- Run `pytest` before sending a change; run `scripts/clean_install_check.sh` when packaging or dependencies change.
