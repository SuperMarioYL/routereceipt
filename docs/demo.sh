#!/usr/bin/env bash
# Offline demo: the real CLI against the bundled fixture engine.
#
# The fixture (tests/fake_llamacpp.py) serves answers from suites/smoke.jsonl
# and prints the same "Mean    KLD:" line llama-perplexity prints. In "lost"
# mode the skipped profile gets every fourth item wrong, so the run produces a
# real LOST verdict instead of a hand-written claim of one.
set -euo pipefail
cd "$(dirname "$0")/.."

prompt() {
    printf '\n\033[1;32m$\033[0m %s\n' "$*"
    sleep 0.9
}

rm -rf receipts/flash-next-22tps

prompt "export ROUTERECEIPT_FAKE_MODE=lost ROUTERECEIPT_FAKE_SUITE=suites/smoke.jsonl"
export ROUTERECEIPT_FAKE_MODE=lost
export ROUTERECEIPT_FAKE_SUITE=suites/smoke.jsonl
sleep 0.7

prompt "uv run routereceipt plan --claim examples/flash-next-22tps.yaml"
uv run routereceipt plan --claim examples/flash-next-22tps.yaml
sleep 1.3

prompt "uv run routereceipt audit --claim examples/flash-next-22tps.yaml"
uv run routereceipt audit --claim examples/flash-next-22tps.yaml
sleep 1.3

prompt "sed -n '1,32p' receipts/flash-next-22tps/receipt.md"
sed -n '1,32p' receipts/flash-next-22tps/receipt.md
sleep 1.3

prompt "uv run routereceipt verify receipts/flash-next-22tps/receipt.json"
uv run routereceipt verify receipts/flash-next-22tps/receipt.json
sleep 1.0
