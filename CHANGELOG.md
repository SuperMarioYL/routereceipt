# Changelog

All notable changes to RouteReceipt are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-09

The receipt's headline numbers are now recomputed by `verify`, and the two ways a
bad input could crash the CLI are ordinary errors instead.

### Fixed

- `verify` recomputes `speed.tps_full`, `speed.tps_skipped` and
  `speed.delta_pct` from the recorded cells instead of only type-checking them,
  so a receipt whose median tok/s was edited reports `DRIFT`. `audit` and
  `verify` now build that block from one shared function.
- An engine that dies before serving is reported as a one-line `error:` and
  exit 2 by `audit` and `verify --replay`, not as an internal traceback with
  exit 1.
- The Markdown cell escape escapes its own backslash, so a prompt or answer
  containing `\|` no longer splits the per-item table into an extra column.
- A claim file that is not valid UTF-8 is reported as a malformed claim and
  exits 2, matching `load_suite`'s existing handling.

## [0.1.0] - 2026-11-03

First release. RouteReceipt audits one published local-MoE speed claim by
running the same suite under full routing and skipped routing, then writing a
receipt you can paste under the claim.

### Added

- **Validated routing plans.** `routereceipt plan` reads the architecture from
  the GGUF header instead of a config field, fingerprints every shard by size
  and head/tail hash, and prints both manifests with the engine build and the
  exact argv. It exits 2 on a missing shard or binary, an override that is not
  strictly below the GGUF original, an override key that does not match the
  architecture, or an array-valued `expert_used_count` that llama.cpp would
  ignore. A skipped profile can be the same model with a lower expert count or
  a different, REAP-pruned GGUF with no override.
- **Paired audit with a recomputable verdict.** `routereceipt audit` runs the
  suite once per profile through `llama-server`, grades short answers by exact
  match after normalization, and writes `receipt.json`, `receipt.md`,
  `cells.jsonl` and `kld.log`. The card contains both manifests, median tok/s
  per profile, a paired fidelity delta with a seeded 95% bootstrap interval,
  the item resolution, KLD measured by two `llama-perplexity` passes (reported
  as 1 standard error), and one of `HELD`, `LOST` or `UNDECIDED`. A vocabulary
  mismatch between the two GGUFs records KLD as unavailable instead of
  reporting the tool's meaningless number.
- **Integrity and replay verification.** `routereceipt verify` recomputes every
  cell, the paired statistics, the verdict and the Markdown from the JSON, so
  an edited receipt reports `DRIFT`. `--replay` re-runs a profile after
  checking the model fingerprint and engine build, and reports `MATCH` or
  `DRIFT`.
- **Bilingual docs and an offline demo.** The English and Simplified Chinese
  READMEs share the same facts and limits. `docs/demo.cast` is an asciicast v2
  recording of `plan` → `audit` → `receipt.md` → `verify` against the bundled
  fixture engine, with `docs/demo.tape` as the GIF rendering script.
- **Release plumbing.** CI runs the test suite on Python 3.12 without a GPU.
  Pushing a `v*` tag builds an sdist and wheel, attaches them and their
  SHA-256 checksums to the GitHub release, and can publish to PyPI when the
  repository enables it.

[0.2.0]: https://github.com/SuperMarioYL/routereceipt/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/SuperMarioYL/routereceipt/releases/tag/v0.1.0
