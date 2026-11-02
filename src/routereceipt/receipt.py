"""Receipt document shapes and the human-readable plan.

``receipt.json`` is the artifact of record; the Markdown card renders from it.
The manifest block a receipt carries is therefore the same ``Manifest`` objects
the plan command prints here, which keeps one definition of provenance.
"""

from __future__ import annotations

import shlex
from typing import Any

from .claim import Manifest, Plan

SCHEMA = "routereceipt/v1"

_LABEL_WIDTH = 9


def plan_document(plan: Plan) -> dict[str, Any]:
    """The JSON body a later receipt embeds, minus measured cells."""
    return {
        "schema": SCHEMA,
        "claim": {
            "id": plan.claim_id,
            "source_url": plan.source_url,
            "claimed_tps": plan.claimed_tps,
            "claimed_settings": plan.claimed_settings,
        },
        "manifest": {
            profile_id: manifest.model_dump(mode="json")
            for profile_id, manifest in plan.manifests.items()
        },
    }


def render_plan(plan: Plan, *, full_hash: bool = False) -> str:
    """Print both manifests; ``--full-hash`` widens the fingerprint."""
    lines = [
        f"{'claim':<{_LABEL_WIDTH}}{plan.claim_id}   "
        f"claimed {_tps(plan.claimed_tps)} tok/s",
        f"{'':<{_LABEL_WIDTH}}source {plan.source_url}",
    ]
    lines.extend(_manifest_lines(plan.full, plan, full_hash=full_hash))
    lines.extend(_manifest_lines(plan.skipped, plan, full_hash=full_hash))
    return "\n".join(lines)


def _manifest_lines(manifest: Manifest, plan: Plan, *, full_hash: bool) -> list[str]:
    label = " " * _LABEL_WIDTH
    model = (
        "same model"
        if manifest.kind == "skipped" and manifest.model == plan.full.model
        else manifest.model
    )
    digest = (
        manifest.identity.digest if full_hash else manifest.identity.digest[:12]
    )
    lines = [
        f"{manifest.kind:<{_LABEL_WIDTH}}{model}",
        f"{label}arch {manifest.arch}  experts {_experts(manifest)}  "
        f"shards {len(manifest.identity.shards)}/{len(manifest.identity.shards)}",
        f"{label}fprint {digest}  engine build {manifest.engine_build}  "
        f"({manifest.engine_bin})",
        f"{label}ppl build {manifest.perplexity_build}  ({manifest.perplexity_bin})",
    ]
    if manifest.overrides:
        rendered = " ".join(
            f"{key}=int:{value}" for key, value in manifest.overrides.items()
        )
        lines.append(f"{label}override {rendered}")
    sampling = " ".join(f"{key} {value:g}" for key, value in manifest.sampling.items())
    lines.append(f"{label}sampling {sampling}")
    lines.append(f"{label}argv {shlex.join(manifest.argv)}")
    return lines


def _experts(manifest: Manifest) -> str:
    used = "?" if manifest.expert_used_count is None else str(manifest.expert_used_count)
    total = "?" if manifest.expert_count is None else str(manifest.expert_count)
    if manifest.overrides:
        override = next(iter(manifest.overrides.values()))
        return f"{used} -> {override} of {total}"
    return f"{used}/{total}"


def _tps(claimed: float | None) -> str:
    return "unknown" if claimed is None else str(claimed)
