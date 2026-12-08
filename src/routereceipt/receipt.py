"""Receipt document: statistics, Markdown rendering and integrity checks.

``receipt.json`` is the artifact of record; ``receipt.md`` is rendered from it
and nothing else. Keeping the renderer pure is what makes "re-render from JSON"
a byte-for-byte check rather than a hope.

The verdict rules live here because both sides use them: ``audit`` writes the
verdict, ``verify`` recomputes it from the recorded cells. One implementation
means a receipt cannot drift simply because two code paths disagree.
"""

from __future__ import annotations

import json
import random
import re
import shlex
import unicodedata
from pathlib import Path
from typing import Any

from .claim import Manifest, Plan

SCHEMA = "routereceipt/v1"
MIN_ITEMS = 16
DEFAULT_RESAMPLES = 2000
DEFAULT_SEED = 0

_LABEL_WIDTH = 9
_ANSWER_PREFIX = re.compile(r"^(?:final\s+answer|answer)\s*[:\-]\s*", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Answer extraction and grading
# ---------------------------------------------------------------------------


def extract_answer(content: str) -> str:
    """Take the short answer out of a completion.

    The suite asks for one line, so the first non-empty line is the answer.
    Models still like to prefix it with "Answer:" or wrap it in emphasis; both
    are removed here rather than in the comparison, so the stored answer is the
    value a human would read off the card.
    """
    text = content.strip()
    for line in text.splitlines():
        if line.strip():
            text = line.strip()
            break
    text = _ANSWER_PREFIX.sub("", text)
    text = text.strip("*_` \t")
    text = text.rstrip(".,;:!?")
    return text.strip(" \t*_`\"'")


def normalize_answer(text: str) -> str:
    """Case, spacing and trailing punctuation are not part of a short answer."""
    text = unicodedata.normalize("NFKC", text)
    text = text.strip().lower()
    text = text.strip(" \t\r\n\"'`*_.,;:!?")
    return re.sub(r"\s+", " ", text)


def answers_match(answer: str, expected: str) -> bool:
    return normalize_answer(extract_answer(answer)) == normalize_answer(expected)


# ---------------------------------------------------------------------------
# Paired statistics and the verdict
# ---------------------------------------------------------------------------


def paired_bootstrap(
    pairs: list[tuple[bool, bool]], *, resamples: int, seed: int
) -> tuple[float, float, float]:
    """Percentile bootstrap over paired per-item correctness.

    Items, not tokens, are the resampling unit: one prompt is one observation.
    The generator is seeded so the interval is reproducible from the receipt.
    Returns ``(delta_pp, ci_low_pp, ci_high_pp)``.
    """
    n = len(pairs)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(resamples):
        full = 0
        skipped = 0
        for _ in range(n):
            full_ok, skipped_ok = pairs[rng.randrange(n)]
            full += full_ok
            skipped += skipped_ok
        deltas.append((skipped - full) / n)
    deltas.sort()
    low_index = min(resamples - 1, int(0.025 * resamples))
    high_index = min(resamples - 1, int(0.975 * resamples) - 1)
    high_index = max(low_index, high_index)
    full_total = sum(1 for full_ok, _ in pairs if full_ok)
    skipped_total = sum(1 for _, skipped_ok in pairs if skipped_ok)
    delta = (skipped_total - full_total) / n
    return (
        round(delta * 100.0, 2) + 0.0,
        round(deltas[low_index] * 100.0, 2) + 0.0,
        round(deltas[high_index] * 100.0, 2) + 0.0,
    )


def fidelity_block(
    items_total: int,
    pairs: list[tuple[bool, bool]],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """The fidelity block both the audit and the verifier build."""
    measured = len(pairs)
    correct_full = sum(1 for full_ok, _ in pairs if full_ok)
    correct_skipped = sum(1 for _, skipped_ok in pairs if skipped_ok)
    delta_pp, ci_low, ci_high = paired_bootstrap(
        pairs, resamples=resamples, seed=seed
    )
    return {
        "items": items_total,
        "measured": measured,
        "correct_full": correct_full,
        "correct_skipped": correct_skipped,
        "acc_full": round(correct_full / measured, 6) if measured else 0.0,
        "acc_skipped": round(correct_skipped / measured, 6) if measured else 0.0,
        "delta_pp": delta_pp,
        "ci95": [ci_low, ci_high],
        "resolution_pp": round(100.0 / items_total, 2) if items_total else 0.0,
        "bootstrap": {"resamples": resamples, "seed": seed},
        "method": "paired percentile bootstrap over per-item correctness",
    }


def median_tps(cells: list[dict[str, Any]]) -> float:
    """Median tok/s over one profile's cells; the caller passes at least one."""
    values = sorted(float(cell["tps"]) for cell in cells)
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    return (values[middle - 1] + values[middle]) / 2.0


def speed_block(
    full_cells: list[dict[str, Any]], skipped_cells: list[dict[str, Any]]
) -> dict[str, Any]:
    """The speed block, derived only from the two profiles' recorded cells."""
    tps_full = median_tps(full_cells)
    tps_skipped = median_tps(skipped_cells)
    delta = (
        round((tps_skipped - tps_full) / tps_full * 100.0, 2) if tps_full else None
    )
    return {
        "tps_full": round(tps_full, 2),
        "tps_skipped": round(tps_skipped, 2),
        "delta_pct": delta,
    }


def manifests_comparable(manifests: dict[str, dict[str, Any]]) -> bool:
    """Two profiles are comparable only when they differ in routing alone.

    ``resolve_plan`` already refuses a mismatched pair; this check exists for
    receipts read back from disk, where anything could have been edited.
    """
    if len(manifests) != 2:
        return False
    kinds = sorted(manifest.get("kind") for manifest in manifests.values())
    if kinds != ["full", "skipped"]:
        return False
    full = next(m for m in manifests.values() if m.get("kind") == "full")
    skipped = next(m for m in manifests.values() if m.get("kind") == "skipped")
    return (
        full.get("arch") == skipped.get("arch")
        and full.get("engine_build") == skipped.get("engine_build")
        and full.get("perplexity_build") == skipped.get("perplexity_build")
        and full.get("sampling") == skipped.get("sampling")
    )


def decide_verdict(
    fidelity: dict[str, Any],
    *,
    items: int,
    comparable: bool,
) -> tuple[str, list[str]]:
    """HELD, LOST or UNDECIDED, with the reason a reader can check."""
    if items < MIN_ITEMS:
        return "UNDECIDED", [
            f"suite has {items} items; at least {MIN_ITEMS} are required to resolve a delta"
        ]
    measured = int(fidelity.get("measured", 0))
    if measured < items:
        return "UNDECIDED", [
            f"{items - measured} item(s) have no paired cell; a paired delta needs both profiles"
        ]
    if not comparable:
        return "UNDECIDED", [
            "profiles differ in engine build, architecture or sampling, so the runs are not paired"
        ]
    low, high = fidelity["ci95"]
    delta = float(fidelity["delta_pp"])
    interval = f"paired delta {delta:+.1f} pp, 95% CI {low:+.1f} .. {high:+.1f}"
    if low <= 0.0 <= high:
        return "HELD", [f"{interval}: the interval includes zero"]
    if high < 0.0:
        return "LOST", [f"{interval}: the interval excludes zero and the skip lost fidelity"]
    return "HELD", [f"{interval}: the skipped profile measured better"]


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def render_markdown(document: dict[str, Any]) -> str:
    """Render the card from the JSON document only.

    No timestamps, sets or environment reads: the same document always renders
    the same bytes.
    """
    claim = document.get("claim") or {}
    suite = document.get("suite") or {}
    speed = document.get("speed") or {}
    fidelity = document.get("fidelity") or {}
    kld = document.get("kld")
    manifests = document.get("manifest") or {}
    order = _manifest_order(manifests)
    cell_index = {
        (cell["profile_id"], cell["item_id"]): cell for cell in document.get("cells", [])
    }
    items = suite.get("items") or []
    lines: list[str] = []
    lines.append(f"# RouteReceipt: {claim.get('id', 'unknown')}")
    lines.append("")
    lines.append(
        "Paired routing receipt for one published speed claim. The same suite "
        "ran twice on the same machine: full routing and skipped routing."
    )
    lines.append("")
    lines.append("| field | value |")
    lines.append("| --- | --- |")
    lines.append(f"| claim | {_claimed(claim.get('claimed_tps'))} tok/s |")
    lines.append(f"| source | {claim.get('source_url', '')} |")
    lines.append(
        f"| suite | `{suite.get('path', '')}` "
        f"({len(items)} items, sha256 `{_short(suite.get('sha256'))}`) |"
    )
    lines.append(f"| schema | `{document.get('schema', '')}` |")
    for key in sorted(claim.get("claimed_settings") or {}):
        lines.append(
            f"| {_esc(key, 40)} | {_esc(claim['claimed_settings'][key], 80)} |"
        )

    verdict = document.get("verdict", "UNDECIDED")
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append(f"**{verdict}** — {_verdict_sentence(verdict)}")
    lines.append("")
    for reason in document.get("reasons") or []:
        lines.append(f"- {reason}")

    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| profile | routing | median tok/s | suite | KLD vs full (1 SE) |")
    lines.append("| --- | --- | --- | --- | --- |")
    for profile_id in order:
        manifest = manifests[profile_id]
        cells = [
            cell
            for cell in document.get("cells", [])
            if cell["profile_id"] == profile_id
        ]
        correct = sum(1 for cell in cells if cell["correct"])
        tps = (
            speed.get("tps_full")
            if manifest.get("kind") == "full"
            else speed.get("tps_skipped")
        )
        if manifest.get("kind") == "full":
            kld_text = "-"
        elif kld:
            kld_text = f"{kld['mean']:.6f} ± {kld['sigma']:.6f}"
        else:
            kld_text = "unavailable"
        lines.append(
            f"| {profile_id} | {_routing(manifest)} | {_tps(tps)} | "
            f"{correct}/{len(items)} | {kld_text} |"
        )
    lines.append("")
    lines.append(
        f"fidelity delta {fidelity.get('delta_pp', 0.0):+.1f} pp "
        f"(95% CI {fidelity.get('ci95', [0.0, 0.0])[0]:+.1f} .. "
        f"{fidelity.get('ci95', [0.0, 0.0])[1]:+.1f}), "
        f"resolution {fidelity.get('resolution_pp', 0.0):.1f} pp/item"
    )
    if speed.get("delta_pct") is not None:
        lines.append(f"speed delta {speed['delta_pct']:+.1f}% (median, same machine)")

    lines.append("")
    lines.append("## Fidelity")
    lines.append("")
    lines.append("| profile | correct | accuracy |")
    lines.append("| --- | --- | --- |")
    for profile_id in order:
        manifest = manifests[profile_id]
        cells = [
            cell
            for cell in document.get("cells", [])
            if cell["profile_id"] == profile_id
        ]
        correct = sum(1 for cell in cells if cell["correct"])
        accuracy = (
            fidelity.get("acc_full")
            if manifest.get("kind") == "full"
            else fidelity.get("acc_skipped")
        )
        lines.append(
            f"| {profile_id} | {correct}/{len(items)} | {float(accuracy or 0.0):.6f} |"
        )
    bootstrap = fidelity.get("bootstrap") or {}
    lines.append("")
    lines.append(
        f"Paired percentile bootstrap, {bootstrap.get('resamples', 0)} resamples, "
        f"seed {bootstrap.get('seed', 0)}. Grading is exact match after "
        "normalization; there is no model judge."
    )

    lines.append("")
    lines.append("## KL divergence")
    lines.append("")
    if kld:
        lines.append(
            f"Mean KLD {kld['mean']:.6f} ± {kld['sigma']:.6f} "
            f"(1 SE; 95% half-width {1.96 * float(kld['sigma']):.6f}) "
            "against the full-routing logits."
        )
        lines.append("")
        lines.append(f"Method: {kld.get('method', '')}")
        vocabulary = kld.get("vocabulary") or {}
        for profile_id in ("full", "skipped"):
            entry = vocabulary.get(profile_id) or {}
            lines.append(
                f"- {profile_id} vocabulary: size {entry.get('size')}, "
                f"tokenizer sha256 `{_short(entry.get('tokenizer_sha256'))}`"
            )
    else:
        lines.append(f"KLD unavailable: {document.get('kld_reason') or 'not measured'}")

    lines.append("")
    lines.append("## Per-item results")
    lines.append("")
    lines.append("| item | prompt | expected | full | skipped | delta |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    full_id = next(
        (pid for pid in order if manifests[pid].get("kind") == "full"), None
    )
    skipped_id = next(
        (pid for pid in order if manifests[pid].get("kind") == "skipped"), None
    )
    for item in items:
        item_id = item.get("id")
        full_cell = cell_index.get((full_id, item_id)) if full_id else None
        skipped_cell = cell_index.get((skipped_id, item_id)) if skipped_id else None
        lines.append(
            "| {id} | {prompt} | {expected} | {full} | {skipped} | {delta} |".format(
                id=_esc(item_id, 12),
                prompt=_esc(item.get("prompt", ""), 44),
                expected=_esc(item.get("answer", ""), 24),
                full=_cell_text(full_cell),
                skipped=_cell_text(skipped_cell),
                delta=_cell_delta(full_cell, skipped_cell),
            )
        )

    lines.append("")
    lines.append("## Manifests")
    for profile_id in order:
        lines.extend(_manifest_section(profile_id, manifests[profile_id]))

    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append(
        "The verdict covers the suite supplied with this claim. The bundled "
        "24-item smoke suite is a template, not AIME25 and not a capability "
        "leaderboard; with 24 items one item is "
        f"{float(fidelity.get('resolution_pp', 0.0)):.1f} pp. The card is "
        "rendered only from `receipt.json`, so `routereceipt verify` can "
        "recompute it."
    )
    lines.append("")
    return "\n".join(lines)


def _manifest_order(manifests: dict[str, dict[str, Any]]) -> list[str]:
    order = [
        profile_id
        for profile_id, manifest in manifests.items()
        if manifest.get("kind") == "full"
    ]
    order.extend(
        profile_id
        for profile_id, manifest in manifests.items()
        if manifest.get("kind") != "full"
    )
    return order


def _manifest_section(profile_id: str, manifest: dict[str, Any]) -> list[str]:
    identity = manifest.get("identity") or {}
    overrides = manifest.get("overrides") or {}
    sampling = manifest.get("sampling") or {}
    sampling_text = " ".join(f"{key} {value}" for key, value in sampling.items())
    kind = str(manifest.get("kind", "?"))
    heading = profile_id if profile_id == kind else f"{profile_id} ({kind})"
    lines = [
        "",
        f"### {heading}",
        "",
        "| field | value |",
        "| --- | --- |",
        f"| model | `{_esc(manifest.get('model', ''), 120)}` |",
        f"| arch | {_esc(manifest.get('arch', ''), 40)} |",
        f"| experts | {_experts(manifest)} |",
        f"| overrides | {_overrides(overrides)} |",
        f"| fingerprint | `{identity.get('digest', '')}` |",
        f"| fingerprint method | {_esc(identity.get('method', ''), 120)} |",
        f"| engine | {_esc(manifest.get('engine_build', ''), 40)} "
        f"(`{_esc(manifest.get('engine_bin', ''), 120)}`) |",
        f"| perplexity | {_esc(manifest.get('perplexity_build', ''), 40)} "
        f"(`{_esc(manifest.get('perplexity_bin', ''), 120)}`) |",
        f"| sampling | {_esc(sampling_text, 80)} |",
        f"| argv | `{_esc(' '.join(manifest.get('argv') or []), 700)}` |",
    ]
    return lines


def _verdict_sentence(verdict: str) -> str:
    return {
        "LOST": "the speed was bought with quality",
        "HELD": "the paired delta is within noise, so this suite does not show a loss",
        "UNDECIDED": "this suite cannot resolve the claim",
    }.get(verdict, "unknown verdict")


def _claimed(value: Any) -> str:
    return "unknown" if value is None else str(value)


def _tps(value: Any) -> str:
    return "-" if value is None else f"{float(value):.2f}"


def _short(value: Any) -> str:
    return "-" if not value else str(value)[:12]


def _routing(manifest: dict[str, Any]) -> str:
    used = manifest.get("expert_used_count")
    total = manifest.get("expert_count")
    used_text = "?" if used is None else str(used)
    total_text = "?" if total is None else str(total)
    overrides = manifest.get("overrides") or {}
    if overrides:
        return f"{used_text} -> {next(iter(overrides.values()))} of {total_text}"
    return f"{used_text}/{total_text}"


def _experts(manifest: dict[str, Any]) -> str:
    return _routing(manifest)


def _overrides(overrides: dict[str, Any]) -> str:
    if not overrides:
        return "none"
    return ", ".join(f"{key}=int:{value}" for key, value in overrides.items())


def _cell_text(cell: dict[str, Any] | None) -> str:
    if cell is None:
        return "(missing)"
    answer = cell.get("answer") or ""
    marker = "ok" if cell.get("correct") else "no"
    return f"{_esc(answer or '(empty)', 24)} {marker}"


def _cell_delta(full: dict[str, Any] | None, skipped: dict[str, Any] | None) -> str:
    if full is None or skipped is None:
        return ""
    if full.get("correct") and not skipped.get("correct"):
        return "lost"
    if skipped.get("correct") and not full.get("correct"):
        return "gained"
    return ""


def _esc(value: Any, limit: int) -> str:
    text = " ".join(str(value).split())
    if len(text) > limit:
        text = text[: max(0, limit - 3)] + "..."
    # Escaping happens after truncation so a cut never leaves half an escape
    # sequence. The cell escape is a backslash, so a backslash already in the
    # text has to be escaped before the pipe it might precede.
    return text.replace("\\", "\\\\").replace("|", "\\|")


# ---------------------------------------------------------------------------
# Integrity verification
# ---------------------------------------------------------------------------


def load_document(path: str | Path) -> dict[str, Any]:
    """Read a receipt, surfacing JSON problems as a plain message."""
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read receipt {path}: {exc}") from exc
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"receipt {path} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"receipt {path} must be a JSON object")
    return document


def verify_integrity(
    document: dict[str, Any], *, markdown_path: str | Path | None = None
) -> list[str]:
    """Recompute the receipt from its own cells; return drift reasons.

    An empty list means INTEGRITY OK. Structural problems return early: on a
    malformed document there is nothing trustworthy to recompute from.
    """
    problems: list[str] = []
    if document.get("schema") != SCHEMA:
        problems.append(
            f"schema is {document.get('schema')!r}, expected {SCHEMA!r}"
        )

    suite = document.get("suite") or {}
    items = suite.get("items")
    if not isinstance(items, list) or not items:
        return problems + ["suite.items is missing or empty"]
    item_ids: list[str] = []
    expected: dict[str, str] = {}
    for item in items:
        item_id = item.get("id") if isinstance(item, dict) else None
        if not isinstance(item_id, str) or not item_id:
            return problems + ["suite item without an id"]
        if item_id in expected:
            return problems + [f"duplicate suite item id: {item_id}"]
        item_ids.append(item_id)
        expected[item_id] = str(item.get("answer", ""))

    manifests = document.get("manifest") or {}
    if not isinstance(manifests, dict) or not manifests:
        return problems + ["manifest is missing"]
    by_kind: dict[str, list[str]] = {}
    for profile_id, manifest in manifests.items():
        if not isinstance(manifest, dict):
            return problems + [f"manifest {profile_id} is not an object"]
        by_kind.setdefault(str(manifest.get("kind")), []).append(profile_id)
    if (
        sorted(by_kind) != ["full", "skipped"]
        or len(by_kind["full"]) != 1
        or len(by_kind["skipped"]) != 1
    ):
        return problems + ["manifest must contain exactly one full and one skipped profile"]

    cells = document.get("cells")
    if not isinstance(cells, list):
        return problems + ["cells is missing"]
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for cell in cells:
        if not isinstance(cell, dict):
            return problems + ["a cell is not an object"]
        profile_id = cell.get("profile_id")
        item_id = cell.get("item_id")
        if profile_id not in manifests:
            problems.append(f"cell names unknown profile: {profile_id}")
            continue
        if item_id not in expected:
            problems.append(f"cell names unknown item: {item_id}")
            continue
        key = (str(profile_id), str(item_id))
        if key in grouped:
            problems.append(f"duplicate cell: {key[0]}/{key[1]}")
            continue
        grouped[key] = cell
        recomputed = answers_match(str(cell.get("answer", "")), expected[str(item_id)])
        if bool(cell.get("correct")) != recomputed:
            problems.append(
                f"cell {key[0]}/{key[1]}: stored correct="
                f"{bool(cell.get('correct'))}, recomputed={recomputed}"
            )
        tps = cell.get("tps")
        if not isinstance(tps, (int, float)) or tps < 0:
            problems.append(f"cell {key[0]}/{key[1]}: tps is not a non-negative number")
        if not cell.get("output_sha"):
            problems.append(f"cell {key[0]}/{key[1]}: output_sha is missing")

    full_id = by_kind["full"][0]
    skipped_id = by_kind["skipped"][0]
    pairs: list[tuple[bool, bool]] = []
    for item_id in item_ids:
        full_cell = grouped.get((full_id, item_id))
        skipped_cell = grouped.get((skipped_id, item_id))
        if full_cell is None or skipped_cell is None:
            continue
        pairs.append(
            (bool(full_cell.get("correct")), bool(skipped_cell.get("correct")))
        )

    fidelity = document.get("fidelity") or {}
    bootstrap = fidelity.get("bootstrap") or {}
    try:
        resamples = int(bootstrap.get("resamples", DEFAULT_RESAMPLES))
        seed = int(bootstrap.get("seed", DEFAULT_SEED))
    except (TypeError, ValueError):
        resamples, seed = DEFAULT_RESAMPLES, DEFAULT_SEED
    recomputed_fidelity = fidelity_block(
        len(item_ids), pairs, resamples=resamples, seed=seed
    )
    for key in (
        "items",
        "measured",
        "correct_full",
        "correct_skipped",
        "acc_full",
        "acc_skipped",
        "delta_pp",
        "ci95",
        "resolution_pp",
    ):
        if fidelity.get(key) != recomputed_fidelity[key]:
            problems.append(
                f"fidelity.{key} is {fidelity.get(key)!r}, "
                f"recomputed {recomputed_fidelity[key]!r}"
            )

    recomputed_verdict, _reasons = decide_verdict(
        recomputed_fidelity,
        items=len(item_ids),
        comparable=manifests_comparable(manifests),
    )
    if document.get("verdict") != recomputed_verdict:
        problems.append(
            f"verdict is {document.get('verdict')!r}, "
            f"recomputed {recomputed_verdict!r}"
        )

    kld = document.get("kld")
    if kld is None:
        if not document.get("kld_reason"):
            problems.append("kld is null but kld_reason does not say why")
    else:
        if "ci95" in kld:
            problems.append(
                "kld.ci95 is not allowed: KLD uncertainty is sigma, one standard error"
            )
        if not isinstance(kld.get("mean"), (int, float)):
            problems.append("kld.mean is not a number")
        if not isinstance(kld.get("sigma"), (int, float)) or kld["sigma"] < 0:
            problems.append("kld.sigma is missing or negative")
        if not kld.get("text_sha"):
            problems.append("kld.text_sha is missing")

    speed = document.get("speed") or {}
    for key in ("tps_full", "tps_skipped"):
        value = speed.get(key)
        if not isinstance(value, (int, float)) or value < 0:
            problems.append(f"speed.{key} is not a non-negative number")
    full_cells = [cell for key, cell in grouped.items() if key[0] == full_id]
    skipped_cells = [cell for key, cell in grouped.items() if key[0] == skipped_id]
    if (
        full_cells
        and skipped_cells
        and all(
            isinstance(cell.get("tps"), (int, float))
            for cell in full_cells + skipped_cells
        )
    ):
        recomputed_speed = speed_block(full_cells, skipped_cells)
        for key in ("tps_full", "tps_skipped", "delta_pct"):
            if speed.get(key) != recomputed_speed[key]:
                problems.append(
                    f"speed.{key} is {speed.get(key)!r}, "
                    f"recomputed {recomputed_speed[key]!r}"
                )

    if markdown_path is not None and Path(markdown_path).is_file():
        rendered = render_markdown(document)
        if Path(markdown_path).read_text(encoding="utf-8") != rendered:
            problems.append("receipt.md does not match a re-render of receipt.json")

    return problems


# ---------------------------------------------------------------------------
# The m1 plan card
# ---------------------------------------------------------------------------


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
        f"claimed {_tps_text(plan.claimed_tps)} tok/s",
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
        f"{label}arch {manifest.arch}  experts {_plan_experts(manifest)}  "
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


def _plan_experts(manifest: Manifest) -> str:
    used = "?" if manifest.expert_used_count is None else str(manifest.expert_used_count)
    total = "?" if manifest.expert_count is None else str(manifest.expert_count)
    if manifest.overrides:
        override = next(iter(manifest.overrides.values()))
        return f"{used} -> {override} of {total}"
    return f"{used}/{total}"


def _tps_text(claimed: float | None) -> str:
    return "unknown" if claimed is None else str(claimed)
