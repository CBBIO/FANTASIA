# Changelog

## Unreleased

- Report reference restore errors and reject unreadable archives before resetting the database.
- Stop annotation when the reference database is empty. The bundled configurations also fail when workers discard tasks.
- Accept local database dumps and complete downloads before putting them in the reference cache.
- Resolve bundled configuration files outside the repository root and skip alignment metrics for empty sequence pairs.

- Reorganized user documentation around Getting started, User guide,
  Deployment, Reference, Explanation, Benchmarks, Performance,
  Troubleshooting, and Development.
- Added an executable first-run path, configuration/output references,
  documentation smoke checks, and a maintainer audit.
- Corrected Python/Sphinx requirements, reference URLs, distance-setting paths,
  `k` syntax, taxonomy behavior, and gzip FASTA guidance.
- Removed obsolete CAFA analysis pages and branding logo assets.

## 4.2.0

- Require PIS 3.2.1 for residue-only pooling.
- Publish the [GOA November 2026 multilayer reference database](https://doi.org/10.5281/zenodo.25086406).
  Regenerate older query embeddings before searching the new reference.
- Add reproducible reference database build scripts.

## 4.1.1

- See the Git tag and repository history for the release changes.
