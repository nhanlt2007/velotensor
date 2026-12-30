# Release checklist

VeloTensor is pre-1.0. Increment the minor version for incompatible API
changes and the patch version for compatible fixes. Keep Cargo.toml and
Cargo.lock aligned. Add migration notes to [the changelog](CHANGELOG.md).

1. Select a reviewed commit. Check the [security policy](SECURITY.md),
   lockfile diff and advisory reports. Rebuild from a clean checkout with
   stable Rust. Avoid host-specific CPU flags for distributed builds.
2. Require green native CI on Linux, macOS and Windows, Rust AddressSanitizer
   and dependency checks. CI tests the full optional bridges with CPython
   3.12. For more generated cases set `VT_PROPERTY_EXAMPLES=1000` before
   `pytest -q tests/test_properties.py`. Run `cargo +nightly test --locked
   --lib --target x86_64-unknown-linux-gnu` on Linux with
   `RUSTFLAGS=-Zsanitizer=address`. This instruments compiled Rust code.
   It cannot check every instruction inside hand-written assembly.
3. Reproduce [the benchmark](README.md#build-and-audit) on the recorded
   hardware. Review raw data, misses and repeatability. Generic hosted
   runners supply portability evidence only.
4. Dispatch [candidate wheels](.github/workflows/wheels.yml) on the reviewed
   revision. It builds and tests CPython 3.10–3.14 wheels on all three OSes.
   Linux x86-64 uses Zig with a glibc 2.28 baseline, maturin auditwheel
   checks, platform checks inside and outside the archive and an auditwheel
   dependency report. macOS and Windows use native builds. The workflow
   never publishes packages.
5. Download one artifact per target into a separate directory. Check its
   recorded commit, architecture, version and lockfile hash. Run
   `python tools/wheel_manifest.py DIRECTORY --verify` and
   `gh attestation verify DIRECTORY/*.whl --repo nhanlt2007/velotensor`.
   Verify the attestation's source commit and workflow independently.
   Retain verified artifacts outside temporary Actions storage before use.
6. Require a separate release decision before creating a tag or uploading
   a package. Keep the last known-good wheel and dependency lock for each
   platform. For rollback, stop rollout, reinstall the verified previous
   build in a clean environment and rerun the affected regression tests.
   Yank a faulty published version, notify users and issue a new version.
   Never replace a released wheel in place.

## Safety checks

- Install cargo-fuzz, run `python fuzz/seed.py` and
  `cargo +nightly fuzz run packed -- -runs=100000 -max_len=4096 -seed=1729`.
  The oracle compares decoded integers and i128 totals with the input for
  both delta modes. Preserve failing inputs as regression tests.
- Review each unsafe site with all features enabled. SIMD loads require
  feature dispatch and exact lane counts. The assembly writer requires
  disjoint output tiles and equal input lengths. The audit allocator
  forwards layouts and pointers unchanged. NumPy views must retain the
  PyO3 owner until the last view dies. A reference count under the GIL
  cannot rule out external raw pointers. Keep borrowed inputs stable
  throughout evaluation. Synchronize writers externally.
- Linux runs Rust ASan with leak detection. With psutil installed, run
  `python tools/memory_soak.py --rounds 500` for an extended Python check.
  After 100 warmup cycles, compare median RSS of the first and last five
  rounds of 20 cycles. Growth above 16 MiB or any retained tracked array
  fails. This checks process growth independently of the VIP peak budget.
  Neither this check nor concurrent reader tests prove race or leak freedom.
- For the second differential target run `python fuzz/seed.py` followed by
  `cargo +nightly fuzz run pipeline -- -runs=100000 -max_len=4096 -seed=1730`.
  It compares nullable selections, snapshot edits, dense join projection and
  shared expression nodes against scalar outputs. Hypothesis checks full
  inner/left joins with duplicates and edited keys at the Python API.
- Install nightly rust-src. On Apple Silicon run
  `RUSTFLAGS=-Zsanitizer=thread TSAN_OPTIONS=halt_on_error=1 cargo +nightly test --locked -Zbuild-std --target aarch64-apple-darwin --lib`.
  This covers the Rust tests, including concurrent cache refresh on the same
  snapshot. Python and external consumer threads remain outside that scope.
- The Linux CPython 3.12 candidate also exercises compressed reductions and
  expression evaluation on glibc 2.28 with NumPy 1.26.4, in a container
  with networking disabled. Other Python versions run on the hosted OS.
