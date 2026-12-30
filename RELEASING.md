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
   These are runner-native candidates. Check Linux platform tags before
   distribution. Require an audited manylinux build before publishing
   Linux wheels to PyPI. The workflow never publishes packages.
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
