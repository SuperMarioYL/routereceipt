**English** | [简体中文](./README.zh-CN.md)

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="./docs/hero-static-dark.svg">
    <source media="(prefers-reduced-motion: reduce)" srcset="./docs/hero-static-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./docs/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/hero-light.svg">
    <img src="./docs/hero-light.svg" width="100%" alt="RouteReceipt brand hero: a full 6-of-6 routing profile and a skipped 6-to-4 profile converge into one receipt card showing 23.8 versus 29.6 tokens per second, KLD 0.0412 plus or minus 0.0019 at 1 SE, and a LOST verdict at minus 25.0 percentage points.">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&amp;weight=600&amp;size=22&amp;duration=2800&amp;pause=900&amp;color=B9A8FF&amp;center=true&amp;vCenter=true&amp;width=980&amp;lines=One%20suite%2C%20two%20routing%20profiles;Full%206%20of%206%20active%20slots%20vs%20skipped%204%20of%206;Paste%20the%20receipt%20under%20the%20tok%2Fs%20claim">
    <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&amp;weight=600&amp;size=22&amp;duration=2800&amp;pause=900&amp;color=5B3FE0&amp;center=true&amp;vCenter=true&amp;width=980&amp;lines=One%20suite%2C%20two%20routing%20profiles;Full%206%20of%206%20active%20slots%20vs%20skipped%204%20of%206;Paste%20the%20receipt%20under%20the%20tok%2Fs%20claim" alt="RouteReceipt: one suite, two routing profiles, full 6 of 6 active expert slots versus skipped 4 of 6, and a receipt to paste under the tok/s claim.">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/SuperMarioYL/routereceipt/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/SuperMarioYL/routereceipt/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="version 0.2.0" src="https://img.shields.io/badge/version-0.2.0-6C4DF6">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="MIT license" src="https://img.shields.io/badge/license-MIT-22B8CF">
  <img alt="engine: llama.cpp" src="https://img.shields.io/badge/engine-llama.cpp-F2A33A">
</p>

<p align="center">
  <strong>Run the same suite twice — full routing and skipped MoE routing — and get a receipt you can paste under a tok/s claim.</strong>
</p>

A new Flash Next tok/s post asks you to believe that expert skipping bought speed and not silence. RouteReceipt runs your short-answer suite against both routing profiles on your own machine, pairs the results, and writes `receipt.md`: both manifests, median tok/s per profile, KLD against the full-routing logits, a task-fidelity delta with a 95% bootstrap interval, and one verdict — `HELD`, `LOST` or `UNDECIDED`.

It is one Python process orchestrating llama.cpp, not a benchmark service. v0.1 audits llama.cpp GGUF models (including MoE checkpoints such as Flash Next), with two declared profiles and exact-match grading.

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="./docs/architecture-static-dark.svg">
    <source media="(prefers-reduced-motion: reduce)" srcset="./docs/architecture-static-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./docs/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/architecture-light.svg">
    <img src="./docs/architecture-light.svg" width="100%" alt="RouteReceipt architecture: claim.yaml feeds plan, which reads the GGUF and resolves two manifests; full routing keeps 6 of 6 active expert slots (6 of 384 per layer) and skipped routing keeps 4 of 6, both run by llama-server over the 24-item suite; two llama-perplexity passes produce KLD at 1 SE; audit pairs the cells and bootstraps a 95 percent interval; receipt.json and receipt.md are recomputed by verify.">
  </picture>
</p>

## <img src="https://api.iconify.design/tabler/rocket.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> Quickstart

You need Python 3.12 and [`uv`](https://docs.astral.sh/uv/). A real audit also needs `llama-server` and `llama-perplexity`; the fixture example and `plan` work without them, and `plan` needs no GPU.

```bash
git clone https://github.com/SuperMarioYL/routereceipt.git
cd routereceipt
uv sync
```

The bundled example is wired to the offline fixture engine so the first command works before you have a checkpoint:

```bash
uv run routereceipt plan --claim examples/flash-next-22tps.yaml
```

```text
claim    flash-next-22tps   claimed 22.0 tok/s
         source https://www.reddit.com/r/LocalLLaMA/comments/1xk8s6z/
full     examples/fixtures/qwen3.8-flash-next-Q4_K_M-00001-of-00003.gguf
         arch qwen3next  experts 6/384  shards 3/3
         fprint cd8e33067941  engine build deadbee  (tests/fake_llamacpp.py)
         ppl build deadbee  (tests/fake_llamacpp.py)
         ...
skipped  same model
         arch qwen3next  experts 6 -> 4 of 384  shards 3/3
         fprint cd8e33067941  engine build deadbee  (tests/fake_llamacpp.py)
         ppl build deadbee  (tests/fake_llamacpp.py)
         override qwen3next.expert_used_count=int:4
         ...
```

`plan` prints both manifests and exits 2 with a specific message when something would make the comparison dishonest: a missing shard, a missing `llama-server` or `llama-perplexity`, an override key that does not match `general.architecture`, an override that is not strictly below the GGUF original, or an `expert_used_count` that is array-valued (llama.cpp ignores `--override-kv` for arrays).

To audit a real claim, copy the example and replace the model paths, binaries and skip value:

```bash
mkdir -p claims
cp examples/flash-next-22tps.yaml claims/mine.yaml
$EDITOR claims/mine.yaml

uv run routereceipt plan  --claim claims/mine.yaml
uv run routereceipt audit --claim claims/mine.yaml
uv run routereceipt verify receipts/mine/receipt.json
```

`audit` runs two sequential `llama-server` sessions (one per profile), then, when the claim supplies KLD text and the two GGUFs share a vocabulary, two `llama-perplexity` passes for KLD. It writes `receipt.json` (the artifact of record), `receipt.md` (rendered only from the JSON), `cells.jsonl`, `kld.log` and the intermediate `kld-base.logits` under `receipts/<claim-id>/`. `verify` recomputes every cell, the paired statistics, the verdict and the Markdown, and reports `INTEGRITY OK` or `DRIFT`. Add `--replay` to re-run a profile and compare output hashes.

## <img src="https://api.iconify.design/tabler/player-play.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> Demo

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="./docs/process-static-dark.svg">
    <source media="(prefers-reduced-motion: reduce)" srcset="./docs/process-static-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./docs/process-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/process-light.svg">
    <img src="./docs/process-light.svg" width="100%" alt="RouteReceipt process: plan resolves two manifests, audit runs both profiles and writes receipt.json and receipt.md, verify recomputes every cell and the Markdown, and the verdict branches into HELD when the 95 percent interval includes zero, LOST when it excludes zero and fidelity fell, or UNDECIDED for fewer than 16 items, a missing pair, or mismatched manifests.">
  </picture>
</p>

The demo is a real CLI run, recorded with asciinema against the bundled offline fixture engine — not a mocked-up terminal. Play it with [`asciinema`](https://asciinema.org/):

```bash
asciinema play docs/demo.cast
```

The cast ([`docs/demo.cast`](./docs/demo.cast), asciicast v2) covers `plan` → `audit` → `receipt.md` → `verify`. The recording is produced by [`docs/demo.sh`](./docs/demo.sh); `vhs docs/demo.tape` renders the same run as a GIF if you prefer one.

The fixture (`tests/fake_llamacpp.py`) serves answers from `suites/smoke.jsonl`, prints the same `Mean    KLD:` summary line llama-perplexity prints, and with `ROUTERECEIPT_FAKE_MODE=lost ROUTERECEIPT_FAKE_SUITE=suites/smoke.jsonl` makes the skipped profile miss every fourth item. That is what the cast exercises, so the verdict below is a real output of the code path — and a statement about the fixture, not about a checkpoint:

```text
$ export ROUTERECEIPT_FAKE_MODE=lost ROUTERECEIPT_FAKE_SUITE=suites/smoke.jsonl
$ uv run routereceipt audit --claim examples/flash-next-22tps.yaml
[full] server up   24/24 items   median 23.8 tok/s
[kld] llama-perplexity -c 256: mean 0.0412 ± 0.0019 (1 SE)
[skipped] server up   24/24 items   median 29.6 tok/s
verdict LOST: paired delta -25.0 pp, 95% CI -41.7 .. -8.3: the interval excludes zero and the skip lost fidelity
wrote receipts/flash-next-22tps/receipt.md
```

The summary from the generated `receipt.md`:

| profile | routing | median tok/s | suite | KLD vs full (1 SE) |
| --- | --- | --- | --- | --- |
| full | 6/384 | 23.80 | 24/24 | - |
| skipped | 6 -> 4 of 384 | 29.60 | 18/24 | 0.041200 ± 0.001900 |

```text
fidelity delta -25.0 pp (95% CI -41.7 .. -8.3), resolution 4.2 pp/item
speed delta +24.4% (median, same machine)
```

To produce numbers about your own hardware, point `claims/mine.yaml` at a real GGUF and your llama.cpp build; every figure above comes from the engine's responses, not from the claim file. The same facts are recorded in [`docs/demo-results.json`](./docs/demo-results.json), including the explicit fixture limitations.

## <img src="https://api.iconify.design/tabler/bulb.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> Why

A tok/s post usually shows one number. It rarely shows whether the run kept all routed experts or quietly used fewer of them. On a sparse MoE checkpoint — Flash Next routes each token through a small subset of a much larger expert pool — that knob can move the counter without renaming the model file.

On this checkpoint each layer holds 384 experts: the full profile keeps 6 of 6 active slots — 6 routed experts, 6/384 total per layer — and the skipped profile keeps 4 of 6 (4/384).

One KLD number on one model cannot audit that. The claim is a *configuration*: a model, a quant, engine flags and a routing setting. So RouteReceipt takes the same suite through two profiles and pairs the results item by item:

- **Full routing** — the checkpoint as shipped.
- **Skipped routing** — the same checkpoint with a lower `<arch>.expert_used_count`, or a different GGUF (a REAP-pruned artifact) with no override.

Both profiles get the same suite, the same sampling (`temperature 0`, `seed 0`, 512-token cap) and a recorded engine build. The delta is measured on items, not tokens.

**The verdict is arithmetic on the recorded cells.**

| verdict | rule |
| --- | --- |
| `HELD` | the paired delta's 95% bootstrap CI includes zero (or the skipped profile measured better) |
| `LOST` | the CI excludes zero and the skipped profile lost fidelity |
| `UNDECIDED` | fewer than 16 items, a missing paired cell, or manifests that differ in engine build, architecture or sampling |

`verify` reruns those rules from `receipt.json`; a receipt cannot drift because two code paths disagree.

**Grading is an oracle, not a judge.** Answers are exact-matched after NFKC normalization, case folding, whitespace collapse and trailing-punctuation removal. A fuzzy model judge would make the receipt impossible to recompute.

**KLD needs a second binary.** `llama-server` cannot produce it. `llama-perplexity --kl-divergence` requires a base logits file from a first pass (`--save-all-logits`), so RouteReceipt runs `llama-perplexity` twice on the same text at `-c 256`. The printed uncertainty is one standard error; the card labels it `1 SE` and only shows a 95% half-width as `1.96 × sigma`. llama-perplexity does not fail on a vocabulary mismatch — it logs `inconsistent vocabulary` and keeps going — so RouteReceipt compares vocabulary size and a tokenizer token hash from both GGUFs first and records `kld: null` with a reason instead of inventing a number.

**What the suite can and cannot say.** The bundled `suites/smoke.jsonl` is a 24-item template, not AIME25 and not a capability leaderboard. With 24 items one item is 4.2 pp, which is why the receipt prints both the resolution and the interval and returns `UNDECIDED` below 16 items. The verdict covers the suite you supplied.

## <img src="https://api.iconify.design/tabler/route.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> How it works

```text
claim.yaml
    |
    v
routereceipt  (one Python process)
 |- claim.py    schema, GGUF metadata, shard fingerprint, profile resolution
 |- engine.py   llama-server session + llama-perplexity KLD
 |- audit.py    suite loop, exact match, paired bootstrap, verdict inputs
 \- receipt.py  receipt.json, receipt.md, verify (integrity | replay)
    |
    +--> receipts/<claim-id>/{receipt.json, receipt.md, cells.jsonl, kld.log, kld-base.logits}
```

Two profiles run sequentially: at most one engine child exists at a time, so timing stays attributable and VRAM stays flat. RouteReceipt manages only `--host 127.0.0.1`, a free `--port` it reserves itself, `--no-webui` and `-np 1`; your `engine_args` are passed through verbatim and appear in the manifest, because they are part of the claim.

A manifest records the architecture read from `general.architecture` (never hardcoded), the original and overridden expert counts, a per-shard fingerprint (file size plus head and tail 8 MiB SHA-256; `plan --full-hash` widens the display), the engine and perplexity builds, the argv, and the sampling. The fingerprint method is written into the receipt.

### <img src="https://api.iconify.design/tabler/file-text.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> The claim file

```yaml
id: flash-next-22tps
source_url: https://www.reddit.com/r/LocalLLaMA/comments/1xk8s6z/
claimed_tps: 22.0
claimed_settings:
  model: Qwen3.8-Flash-Next
  quant: Q4_K_M
  engine: llama.cpp
suite: suites/smoke.jsonl
kld_text: suites/kld.txt

full:
  model: /models/qwen3.8-flash-next-Q4_K_M-00001-of-00003.gguf
  shards:
    - /models/qwen3.8-flash-next-Q4_K_M-00001-of-00003.gguf
    - /models/qwen3.8-flash-next-Q4_K_M-00002-of-00003.gguf
    - /models/qwen3.8-flash-next-Q4_K_M-00003-of-00003.gguf
  engine_bin: /opt/llama.cpp/build/bin/llama-server
  perplexity_bin: /opt/llama.cpp/build/bin/llama-perplexity
  engine_args: ["-ngl", "99", "-c", "4096"]

skipped:
  overrides:
    qwen3next.expert_used_count: 4
```

A REAP-pruned GGUF replaces `skipped.overrides` with `skipped.model` (add `shards` if the pruned artifact is sharded); no override is needed. The architecture still has to match the full profile, or `plan` refuses the pair.

### <img src="https://api.iconify.design/tabler/package.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> What you bring

- `llama-server` and `llama-perplexity` from llama.cpp (use the same binaries in both profiles; differing builds are recorded and make the verdict `UNDECIDED`).
- A GGUF (optionally sharded) for the full profile, and either a lower expert count or a pruned GGUF for the skipped profile.
- A JSONL suite: one `{"id", "prompt", "answer"}` object per line, at least 16 items for a resolvable verdict.
- A plain-text file with enough tokens for `llama-perplexity -c 256` (at least 512 tokens).

### <img src="https://api.iconify.design/tabler/circle-off.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> What v0.1 does not do

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="./docs/capabilities-static-dark.svg">
    <source media="(prefers-reduced-motion: reduce)" srcset="./docs/capabilities-static-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./docs/capabilities-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/capabilities-light.svg">
    <img src="./docs/capabilities-light.svg" width="100%" alt="RouteReceipt v0.1 capabilities: ships a llama.cpp GGUF adapter, two declared routing profiles, exact-match grading, a paired 95 percent bootstrap interval, two-pass KLD reported at 1 SE, a 24-item suite template, integrity and replay verification, and local single-user MIT use; explicitly absent are vLLM, SGLang, MLX and TensorRT adapters, expert sweeps or pruning, an LLM judge, benchmark downloads, quant or GPU tuning, a web UI or registry, Windows support, and long-context or agentic traces.">
  </picture>
</p>

- Only llama.cpp. No vLLM, SGLang, MLX or TensorRT-LLM adapters.
- Exactly two declared profiles. No sweep for the best expert count, and no pruning — RouteReceipt consumes a GGUF somebody else produced.
- No scraping a claim from Reddit or Hugging Face. The claim is hand-written YAML.
- No LLM judge, no fuzzy grading, no benchmark download, no multiple-comparison correction.
- No quant ranking, GPU profiling, VRAM tuning or throughput advice.
- No web UI, hosted registry, accounts, teams or cloud runs. Single-user, local, MIT.
- No Windows support, signed receipts or notarized timestamps.
- Single-turn prompts with completions capped at 512 tokens; no long-context or agentic traces.

## <img src="https://api.iconify.design/tabler/map.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> Roadmap

**v0.2.0 — this release.** `verify` recomputes the speed block from the recorded cells, so an edited median tok/s reports `DRIFT`; an engine that dies before serving and a claim that is not valid UTF-8 are one-line errors at exit 2 instead of tracebacks; and the Markdown cell escape handles its own backslash.

**v0.1.0.** Claim validation and both manifest kinds; paired audit with exact-match grading, bootstrap CI and two-pass KLD; integrity and replay verification; bilingual docs and the demo cast.

**Next.** Publish reference receipts for a few real checkpoints (Flash Next Q4_K_M, DeepSeek-V4.1-Flash, one REAP-pruned GGUF) so readers can inspect measured cards, and document the `routereceipt/v1` schema as a standalone format. If receipts get reused, the natural follow-ups are suite bundles and a replay step in CI.

**Not planned.** A hosted receipt registry, a web dashboard, accounts or billing. Other engines are out of scope for v0.1; the receipt format is deliberately engine-agnostic, but the only adapter implemented is llama.cpp.

## <img src="https://api.iconify.design/tabler/license.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> License

MIT. See [LICENSE](./LICENSE).

<p align="center"><sub><a href="./LICENSE">MIT</a> © 2026 SuperMarioYL</sub></p>
