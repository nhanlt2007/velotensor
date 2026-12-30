# Security policy

The project is pre-1.0. Security fixes currently target the tip of main.
For a suspected vulnerability, use GitHub private vulnerability reporting
if enabled, or ask the maintainer for a private channel without posting
sensitive details. Include the affected commit, Python and OS versions,
CPU architecture and a minimal synthetic reproducer. Remove data, credentials
and local paths. A report is not a promise of a specific response time.

## Trust boundaries

- Process only trusted NumPy, DLPack, Torch and Arrow buffer providers.
  Keep input storage alive and unchanged while native code reads it.
  Do not resize or concurrently mutate shared memory.
- Files must remain stable throughout ingestion. Bound input size, window
  widths and join cardinality before accepting a workload. Use process
  resource limits when working with unfamiliar datasets.
- Release candidates use the locked Rust dependency graph. A checksum
  identifies bytes. Verify the independent GitHub attestation and source
  revision before installing distributed artifacts.
- Review RustSec and Python advisory results before promotion. Block release
  on a new unresolved finding, failed integrity check or incorrect result.
  See [release checks](RELEASING.md) for rollback and revalidation.
