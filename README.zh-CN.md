[English](./README.md) | **简体中文**

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="./docs/hero-static-dark.svg">
    <source media="(prefers-reduced-motion: reduce)" srcset="./docs/hero-static-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./docs/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/hero-light.svg">
    <img src="./docs/hero-light.svg" width="100%" alt="RouteReceipt 品牌主视觉：完整 6/6 路由与跳过到 6→4 的两个配置汇入同一张回执卡片；卡片显示 23.8 与 29.6 tok/s、1 SE 的 KLD 0.0412 ± 0.0019，以及 −25.0 个百分点的 LOST 判定。">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&amp;weight=600&amp;size=22&amp;duration=2800&amp;pause=900&amp;color=B9A8FF&amp;center=true&amp;vCenter=true&amp;width=980&amp;lines=%E5%90%8C%E4%B8%80%E5%A5%97%E9%A2%98%EF%BC%8C%E4%B8%A4%E4%B8%AA%E8%B7%AF%E7%94%B1%E9%85%8D%E7%BD%AE;%E5%AE%8C%E6%95%B4%206%2F6%20%E6%BF%80%E6%B4%BB%E4%B8%93%E5%AE%B6%E6%A7%BD%E4%BD%8D%20%E5%AF%B9%E6%AF%94%20%E8%B7%B3%E8%BF%87%204%2F6;%E6%8A%8A%E5%9B%9E%E6%89%A7%E8%B4%B4%E5%9C%A8%20tok%2Fs%20%E8%AF%B4%E6%B3%95%E4%B8%8B%E9%9D%A2">
    <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&amp;weight=600&amp;size=22&amp;duration=2800&amp;pause=900&amp;color=5B3FE0&amp;center=true&amp;vCenter=true&amp;width=980&amp;lines=%E5%90%8C%E4%B8%80%E5%A5%97%E9%A2%98%EF%BC%8C%E4%B8%A4%E4%B8%AA%E8%B7%AF%E7%94%B1%E9%85%8D%E7%BD%AE;%E5%AE%8C%E6%95%B4%206%2F6%20%E6%BF%80%E6%B4%BB%E4%B8%93%E5%AE%B6%E6%A7%BD%E4%BD%8D%20%E5%AF%B9%E6%AF%94%20%E8%B7%B3%E8%BF%87%204%2F6;%E6%8A%8A%E5%9B%9E%E6%89%A7%E8%B4%B4%E5%9C%A8%20tok%2Fs%20%E8%AF%B4%E6%B3%95%E4%B8%8B%E9%9D%A2" alt="RouteReceipt：同一套题、两个路由配置——完整 6/6 个激活专家槽位对比跳过 4/6——以及一张可以直接贴在 tok/s 说法下面的回执。">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/SuperMarioYL/routereceipt/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/SuperMarioYL/routereceipt/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="版本 0.2.0" src="https://img.shields.io/badge/version-0.2.0-6C4DF6">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="MIT 许可证" src="https://img.shields.io/badge/license-MIT-22B8CF">
  <img alt="引擎：llama.cpp" src="https://img.shields.io/badge/engine-llama.cpp-F2A33A">
</p>

<p align="center">
  <strong>同一套题跑两遍——完整路由一遍，跳过 MoE 路由一遍——得到一张可以直接贴在 tok/s 说法下面的回执。</strong>
</p>

又一篇 Flash Next 的 tok/s 帖子说，跳过专家换来了速度，而不是换来了沉默。RouteReceipt 在你自己的机器上，用同一套短答案题分别跑完整路由和跳过路由，把两边逐题配对，写出 `receipt.md`：两份 manifest、各配置的中位 tok/s、相对完整路由 logits 的 KLD、带 95% bootstrap 区间的任务保真度差值，以及一个判定——`HELD`、`LOST` 或 `UNDECIDED`。

它是一个调度 llama.cpp 的 Python 进程，不是评测服务。v0.1 审计 llama.cpp 的 GGUF 模型（包括 Flash Next 这类 MoE 检查点），只接受两个明确声明的配置，判分使用精确匹配。

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="./docs/architecture-static-dark.svg">
    <source media="(prefers-reduced-motion: reduce)" srcset="./docs/architecture-static-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./docs/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/architecture-light.svg">
    <img src="./docs/architecture-light.svg" width="100%" alt="RouteReceipt 架构：claim.yaml 交给 plan，plan 读取 GGUF 并解析出两份 manifest；完整路由保留 6/6 个激活专家槽位（每层 6/384），跳过路由保留 4/6，两者都由 llama-server 跑同一套 24 题；两遍 llama-perplexity 给出 1 SE 的 KLD；audit 逐题配对并做 95% bootstrap 区间；verify 重算 receipt.json 与 receipt.md。">
  </picture>
</p>

## <img src="https://api.iconify.design/tabler/rocket.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> 快速开始

需要 Python 3.12 和 [`uv`](https://docs.astral.sh/uv/)。真正的审计还需要 `llama-server` 和 `llama-perplexity`；fixture 示例和 `plan` 不依赖它们，`plan` 也不需要 GPU。

```bash
git clone https://github.com/SuperMarioYL/routereceipt.git
cd routereceipt
uv sync
```

仓库自带的示例接在离线 fixture 引擎上，所以即使你还没有检查点，第一条命令也能跑通：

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

`plan` 打印两份 manifest；如果某件事会让比较失去意义，它会以退出码 2 和一个具体原因拒绝：缺分片、缺 `llama-server` 或 `llama-perplexity`、override 键与 `general.architecture` 不符、override 没有严格低于 GGUF 原值，或者 `expert_used_count` 是数组（llama.cpp 对数组值会静默忽略 `--override-kv`）。

要审计真实说法，复制示例并替换模型路径、二进制和跳过值：

```bash
mkdir -p claims
cp examples/flash-next-22tps.yaml claims/mine.yaml
$EDITOR claims/mine.yaml

uv run routereceipt plan  --claim claims/mine.yaml
uv run routereceipt audit --claim claims/mine.yaml
uv run routereceipt verify receipts/mine/receipt.json
```

`audit` 依次启动两个 `llama-server` 会话（每个配置一个）；当 claim 提供 KLD 文本且两个 GGUF 词表一致时，再跑两遍 `llama-perplexity` 得到 KLD。它会在 `receipts/<claim-id>/` 下写 `receipt.json`（记录本体）、`receipt.md`（只由 JSON 渲染）、`cells.jsonl`、`kld.log` 和中间产物 `kld-base.logits`。`verify` 会从单元格重算每个判定、配对统计、结论和 Markdown，输出 `INTEGRITY OK` 或 `DRIFT`。加 `--replay` 会重跑一个配置并比对输出哈希。

## <img src="https://api.iconify.design/tabler/player-play.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> 演示

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="./docs/process-static-dark.svg">
    <source media="(prefers-reduced-motion: reduce)" srcset="./docs/process-static-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./docs/process-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/process-light.svg">
    <img src="./docs/process-light.svg" width="100%" alt="RouteReceipt 流程：plan 解析两份 manifest，audit 跑两个配置并写出 receipt.json 与 receipt.md，verify 重算每个单元格与 Markdown；判定随后分支——95% 区间包含 0 时为 HELD，区间不含 0 且保真度下降时为 LOST，题目少于 16、缺少配对或 manifest 不一致时为 UNDECIDED。">
  </picture>
</p>

演示是一次真实的 CLI 运行，用 asciinema 录在仓库自带的离线 fixture 引擎上——不是摆拍的终端。用 [`asciinema`](https://asciinema.org/) 回放：

```bash
asciinema play docs/demo.cast
```

这段 cast（[`docs/demo.cast`](./docs/demo.cast)，asciicast v2）覆盖 `plan` → `audit` → `receipt.md` → `verify`。录制脚本是 [`docs/demo.sh`](./docs/demo.sh)；如果你更想要 GIF，`vhs docs/demo.tape` 可以把同一次运行渲染出来。

fixture（`tests/fake_llamacpp.py`）从 `suites/smoke.jsonl` 取答案，打印与 llama-perplexity 相同的 `Mean    KLD:` 汇总行；设置 `ROUTERECEIPT_FAKE_MODE=lost ROUTERECEIPT_FAKE_SUITE=suites/smoke.jsonl` 后，跳过配置会每隔四题答错一题。cast 跑的就是这个模式，因此下面的判定是代码路径的真实输出——它描述的是 fixture，不是某个检查点的实测结果：

```text
$ export ROUTERECEIPT_FAKE_MODE=lost ROUTERECEIPT_FAKE_SUITE=suites/smoke.jsonl
$ uv run routereceipt audit --claim examples/flash-next-22tps.yaml
[full] server up   24/24 items   median 23.8 tok/s
[kld] llama-perplexity -c 256: mean 0.0412 ± 0.0019 (1 SE)
[skipped] server up   24/24 items   median 29.6 tok/s
verdict LOST: paired delta -25.0 pp, 95% CI -41.7 .. -8.3: the interval excludes zero and the skip lost fidelity
wrote receipts/flash-next-22tps/receipt.md
```

生成的 `receipt.md` 摘要：

| 配置 | 路由 | 中位 tok/s | 套题 | 相对完整路由的 KLD（1 SE） |
| --- | --- | --- | --- | --- |
| full | 6/384 | 23.80 | 24/24 | - |
| skipped | 6 -> 4 of 384 | 29.60 | 18/24 | 0.041200 ± 0.001900 |

```text
fidelity delta -25.0 pp (95% CI -41.7 .. -8.3), resolution 4.2 pp/item
speed delta +24.4% (median, same machine)
```

要得到你自己硬件上的数字，把 `claims/mine.yaml` 指向真实 GGUF 和你的 llama.cpp 构建；上面每个数字都来自引擎响应，而不是 claim 文件。同样的数据也记录在 [`docs/demo-results.json`](./docs/demo-results.json) 中，包括对 fixture 局限的明确说明。

## <img src="https://api.iconify.design/tabler/bulb.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> 为什么

tok/s 帖子通常只给一个数字。它很少说明这轮运行是否保留了全部路由专家，还是悄悄少用了几个。在稀疏 MoE 检查点上——Flash Next 让每个 token 只经过专家池中的一小部分——这个旋钮可以在不改模型文件名的情况下把计数器推高。

在这个检查点上，每一层共有 384 个专家：完整配置保留 6/6 个激活槽位——6 个路由专家，每层 6/384——跳过配置保留 4/6（4/384）。

只对一个模型打印一个 KLD 数字，审计不了这件事。被检验的对象是一个*配置*：模型、量化、引擎参数和路由设置。所以 RouteReceipt 把同一套题跑过两个配置，再逐题配对：

- **完整路由**——检查点原样。
- **跳过路由**——同一检查点，用更低的 `<arch>.expert_used_count`；或者换成另一个 GGUF（REAP 剪枝产物），不加 override。

两个配置使用同一套题、同样的采样（`temperature 0`、`seed 0`、最多 512 token）和记录在案的引擎构建。差值的单位是题，不是 token。

**判定是对已记录单元格做算术。**

| 判定 | 规则 |
| --- | --- |
| `HELD` | 配对差值的 95% bootstrap 区间包含 0（或跳过配置反而更好） |
| `LOST` | 区间不包含 0，且跳过配置丢了保真度 |
| `UNDECIDED` | 少于 16 题、有题目缺少配对单元格，或两份 manifest 的引擎构建、架构、采样不一致 |

`verify` 会从 `receipt.json` 重新执行同一套规则；回执不会因为两条代码路径的分歧而漂移。

**判分是 oracle，不是裁判模型。** 答案经过 NFKC 归一化、大小写折叠、空白合并和尾部标点清理后精确匹配。让模型来模糊打分，回执就无法被别人重算。

**KLD 需要第二个二进制。** `llama-server` 产不出 KLD。`llama-perplexity --kl-divergence` 需要第一遍（`--save-all-logits`）写出的基准 logits 文件，所以 RouteReceipt 在同一份文本、同一个 `-c 256` 上跑两遍 `llama-perplexity`。工具打印的不确定度是一个标准误；卡片标成 `1 SE`，只有可选的 95% 半宽才按 `1.96 × sigma` 显示。llama-perplexity 遇到词表不一致不会失败——它只记一行 `inconsistent vocabulary` 然后继续——因此 RouteReceipt 先比较两个 GGUF 的词表大小和 tokenizer token 哈希，不一致就记录 `kld: null` 并说明原因，绝不编一个数字。

**套题能说明什么、不能说明什么。** 自带的 `suites/smoke.jsonl` 是 24 题的模板，不是 AIME25，也不是能力排行榜。24 题里一题就是 4.2 个百分点，所以回执同时打印分辨率和区间，并在少于 16 题时返回 `UNDECIDED`。判定只覆盖你提供的那套题。

## <img src="https://api.iconify.design/tabler/route.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> 工作原理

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

两个配置串行执行：任何时刻最多只有一个引擎子进程，计时因此可归因，显存占用也保持平稳。RouteReceipt 只管理 `--host 127.0.0.1`、自己预留的空闲 `--port`、`--no-webui` 和 `-np 1`；你的 `engine_args` 原样传入并写进 manifest，因为它们本身就是说法的一部分。

manifest 记录从 `general.architecture` 读出的架构（从不硬编码）、原始和覆盖后的专家数、每个分片的指纹（文件大小加上头尾各 8 MiB 的 SHA-256；`plan --full-hash` 显示完整值）、引擎与 perplexity 构建、argv 和采样设置。指纹方法会写进回执。

### <img src="https://api.iconify.design/tabler/file-text.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> claim 文件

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

如果换成 REAP 剪枝的 GGUF，就把 `skipped.overrides` 换成 `skipped.model`（剪枝产物分片时再加上 `shards`），不需要 override。架构仍须与完整配置一致，否则 `plan` 会拒绝这组配对。

### <img src="https://api.iconify.design/tabler/package.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> 你需要准备什么

- llama.cpp 的 `llama-server` 和 `llama-perplexity`（两个配置用同一组二进制；构建不同会被记录在案，并让判定变成 `UNDECIDED`）。
- 完整配置所需的 GGUF（可分片），以及一个更低的专家数或一个剪枝后的 GGUF。
- 一套 JSONL 题：每行一个 `{"id", "prompt", "answer"}`，至少 16 题才能得到可判定的结论。
- 一个纯文本文件，token 数足够 `llama-perplexity -c 256` 使用（至少 512 token）。

### <img src="https://api.iconify.design/tabler/circle-off.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> v0.1 不做什么

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="./docs/capabilities-static-dark.svg">
    <source media="(prefers-reduced-motion: reduce)" srcset="./docs/capabilities-static-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./docs/capabilities-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/capabilities-light.svg">
    <img src="./docs/capabilities-light.svg" width="100%" alt="RouteReceipt v0.1 能力：提供 llama.cpp GGUF 适配器、两个声明的路由配置、精确匹配判分、配对 95% bootstrap 区间、两遍计算并按 1 SE 报告的 KLD、24 题套题模板、完整性与 replay 校验、本地单用户 MIT 使用；明确不包含 vLLM、SGLang、MLX 与 TensorRT 适配器，专家数扫描或剪枝，LLM 裁判，基准下载，量化或 GPU 调优，Web UI 或 registry，Windows 支持，以及长上下文或 agent 轨迹。">
  </picture>
</p>

- 只支持 llama.cpp。没有 vLLM、SGLang、MLX 或 TensorRT-LLM 适配器。
- 只允许两个声明的配置。不扫描最优专家数，也不做剪枝——RouteReceipt 使用别人产出的 GGUF。
- 不自动抓取 Reddit 或 Hugging Face 上的说法。claim 是手写 YAML。
- 没有 LLM 裁判、模糊评分、基准数据集下载或多重比较校正。
- 不做量化排名、GPU profiling、显存调优或吞吐建议。
- 没有 Web UI、托管 registry、账号、团队或云端运行。单用户、本地、MIT。
- 不支持 Windows，也没有签名回执或可信时间戳。
- 只处理单轮短提示，补全上限 512 token；不做长上下文或 agent 轨迹。

## <img src="https://api.iconify.design/tabler/map.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> 路线图

**v0.2.0——本次发布。** `verify` 会从已记录的 cell 重算 speed 区块，改过的中位 tok/s 会报 `DRIFT`；引擎在开始服务前退出、以及 claim 文件不是合法 UTF-8，都改为一行错误加退出码 2，不再抛栈；Markdown 单元格转义也会处理自身的反斜杠。

**v0.1.0。** 说法校验与两种 manifest；带精确匹配、bootstrap 区间和两遍 KLD 的配对审计；完整性与 replay 校验；双语文档和演示 cast。

**接下来。** 为几个真实检查点（Flash Next Q4_K_M、DeepSeek-V4.1-Flash、一个 REAP 剪枝 GGUF）发布参考回执，让读者能查看实测卡片；把 `routereceipt/v1` schema 整理成独立格式文档。如果回执真的被复用，自然的后续是套题包和 CI 里的 replay 步骤。

**不做。** 托管回执 registry、Web 面板、账号或计费。其他引擎不在 v0.1 范围内；回执格式本身刻意与引擎无关，但目前只实现了 llama.cpp 一个适配器。

## <img src="https://api.iconify.design/tabler/license.svg?color=%235b3fe0&amp;height=22" width="22" height="22" alt=""> 许可证

MIT，见 [LICENSE](./LICENSE)。

<p align="center"><sub><a href="./LICENSE">MIT</a> © 2026 SuperMarioYL</sub></p>
