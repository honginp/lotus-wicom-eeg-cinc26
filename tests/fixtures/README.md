# Synthetic Packaging Fixtures

This directory is empty by default so that no waveform files are committed to Git.

To generate a lightweight synthetic 6-record Challenge-formatted dataset for local Docker or CLI packaging smoke tests, run:

```bash
python scripts/make_synthetic_fixture.py
```

The script writes synthetic waveforms and `SYNTHETIC_FIXTURE` under `tests/fixtures/mini_public/` for container wiring checks via `scripts/docker_smoke.sh`.
