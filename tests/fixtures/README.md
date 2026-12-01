# Smoke fixtures

This folder is intentionally empty of recordings.

To build an obviously synthetic 6-record Challenge-layout fixture for a local
Docker smoke test, run:

    python scripts/make_synthetic_fixture.py

The script writes `tests/fixtures/mini_public/` (three public site labels,
both classes, short synthetic EDFs, and a `SYNTHETIC_FIXTURE` marker).

That fixture is packaging evidence only. It is not official Challenge data
and must not be used as a source of scored-model weights. A model trained on
it is written with `SYNTHETIC_SMOKE_MODEL` and is blocked from loading as the
scored model unless the synthetic-smoke environment flag is set by
`scripts/docker_smoke.sh`.

Do not copy official result trees, sealed training packages, or hidden
Challenge recordings into this folder.
