# Changelog

## Unreleased

- Updated PyO3 to 0.29.3 and the Rust NumPy bindings to 0.29.0.
  This resolves RustSec findings RUSTSEC-2026-0176 and RUSTSEC-2026-0177
  in the previous lockfile.
- Added generated differential checks for compressed snapshots, duplicate
  joins and strided expressions, and memory instrumentation for Rust tests.
- Added candidate wheel checks, manifests, checksums and provenance.
- Preserved rejection of masked tensor input and out-of-range unsigned
  integers. Extreme reductions retry with scaled arithmetic.
- Benchmark verification covers dispatch evidence, raw samples, controls
  and all ten measured thresholds.
