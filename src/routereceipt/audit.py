"""Run the suite under both routing profiles and build the receipt.

``audit`` is the measurement step: two sequential llama-server sessions, one
short-answer grading pass, then two llama-perplexity passes for divergence. It
writes ``receipt.json`` (the artifact of record), ``receipt.md`` (a rendering
of that JSON), ``cells.jsonl`` and ``kld.log`` under ``receipts/<claim>/``.

Two llama.cpp behaviours shape the KLD code:

* ``--kl-divergence`` is a boolean flag; on its own it does nothing useful.
  The second pass must also pass ``--kl-divergence-base <logits>``, and the
  first pass must have saved that file with ``--save-all-logits``. Both passes
  read the same text file at the same ``-c``.
* llama-perplexity does not fail on a vocabulary mismatch. It logs
  ``inconsistent vocabulary``, keeps going, and prints a meaningless mean. So
  the pair's vocabulary identity is checked from the two GGUFs before pass two,
  and a mismatch records ``kld: null`` with the reason instead of a number.

Nothing here needs a GPU or a network: the engine is whatever the claim names,
and the test suite points it at ``tests/fake_llamacpp.py``.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import struct
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import httpx

from .claim import (
    GGUFMeta,
    fingerprint_shards,
    load_claim,
    read_gguf_meta,
    resolve_plan,
)
from .engine import EngineLaunchError, LlamaServer, flag_value, free_port, probe_build
from .receipt import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    SCHEMA,
    answers_match,
    decide_verdict,
    extract_answer,
    fidelity_block,
    manifests_comparable,
    median_tps,
    render_markdown,
    speed_block,
)

KLD_N_CTX = 256
LOGITS_MAGIC = b"_logits_"
LOGITS_HEADER = struct.Struct("<Iii")
REQUEST_TIMEOUT = 600.0

_KLD_LINE = re.compile(r"Mean\s+KLD:\s*([-+0-9.eE]+)\s*±\s*([-+0-9.eE]+)")

KLD_METHOD = (
    "llama-perplexity --kl-divergence with --kl-divergence-base saved from the "
    "full profile; same token text and -c 256 on both passes; sigma is one "
    "standard error, not a 95% interval"
)


class AuditError(RuntimeError):
    """The audit cannot be run or cannot produce an honest receipt."""


@dataclass(frozen=True)
class SuiteItem:
    id: str
    prompt: str
    answer: str


@dataclass(frozen=True)
class KldResult:
    block: dict[str, Any] | None
    reason: str | None
    log: str


@dataclass(frozen=True)
class AuditResult:
    document: dict[str, Any]
    json_path: Path
    markdown_path: Path
    lines: list[str]


# ---------------------------------------------------------------------------
# Suite and KLD text
# ---------------------------------------------------------------------------


def load_suite(path: str | Path) -> tuple[str, list[SuiteItem]]:
    """Read a JSONL suite and return its sha256 plus the items in file order."""
    suite_path = Path(path)
    try:
        raw = suite_path.read_bytes()
    except OSError as exc:
        raise AuditError(f"cannot read suite {suite_path}: {exc}") from exc
    digest = hashlib.sha256(raw).hexdigest()
    items: list[SuiteItem] = []
    seen: set[str] = set()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AuditError(f"suite {suite_path} is not UTF-8: {exc}") from exc
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AuditError(f"suite {suite_path} line {lineno}: {exc}") from exc
        if not isinstance(record, dict):
            raise AuditError(f"suite {suite_path} line {lineno}: not a JSON object")
        item_id = record.get("id")
        prompt = record.get("prompt")
        answer = record.get("answer")
        if not isinstance(item_id, str) or not item_id:
            raise AuditError(f"suite {suite_path} line {lineno}: missing id")
        if not isinstance(prompt, str) or not prompt.strip():
            raise AuditError(f"suite {suite_path} line {lineno}: missing prompt")
        if not isinstance(answer, str) or not answer.strip():
            raise AuditError(f"suite {suite_path} line {lineno}: missing answer")
        if item_id in seen:
            raise AuditError(f"suite {suite_path} line {lineno}: duplicate id {item_id}")
        seen.add(item_id)
        items.append(SuiteItem(id=item_id, prompt=prompt, answer=answer))
    if not items:
        raise AuditError(f"suite {suite_path} has no items")
    return digest, items


def parse_kld_line(text: str) -> tuple[float, float] | None:
    """Parse ``Mean    KLD: %10.6lf ± %10.6lf`` from llama-perplexity stdout."""
    match = _KLD_LINE.search(text)
    if match is None:
        return None
    return float(match.group(1)), float(match.group(2))


def read_logits_header(path: str | Path) -> tuple[int, int, int]:
    """Read the saved-logits header: ``_logits_`` + uint32 n_ctx + int32 n_vocab + n_chunk."""
    try:
        with Path(path).open("rb") as handle:
            head = handle.read(8 + LOGITS_HEADER.size)
    except OSError as exc:
        raise AuditError(f"cannot read base logits {path}: {exc}") from exc
    if len(head) < 8 + LOGITS_HEADER.size or head[:8] != LOGITS_MAGIC:
        raise AuditError(f"base logits {path} does not start with _logits_")
    n_ctx, n_vocab, n_chunk = LOGITS_HEADER.unpack(head[8:])
    return n_ctx, n_vocab, n_chunk


def tokenizer_mismatch(full: GGUFMeta, skipped: GGUFMeta) -> str | None:
    """Return why the pair cannot share a KLD pass, or ``None`` when it can.

    Vocabulary size is the coarse check; the tokenizer token hash catches two
    tokenizers of the same width with different entries.
    """
    if (
        full.tokenizer_sha256
        and skipped.tokenizer_sha256
        and full.tokenizer_sha256 != skipped.tokenizer_sha256
    ):
        return "tokenizer token hash differs between the two GGUFs"
    if full.vocab_size is not None and skipped.vocab_size is not None:
        if full.vocab_size != skipped.vocab_size:
            return (
                f"vocabulary size differs ({full.vocab_size} vs {skipped.vocab_size}); "
                "llama-perplexity only logs 'inconsistent vocabulary' and keeps going"
            )
        return None
    if full.tokenizer_sha256 and skipped.tokenizer_sha256:
        return None
    return "vocabulary size and tokenizer hash are unavailable on at least one GGUF"


# ---------------------------------------------------------------------------
# Engine sessions
# ---------------------------------------------------------------------------


@contextmanager
def _engine_session(argv: list[str], profile_id: str) -> Iterator[None]:
    """Hold one llama-server session; a launch failure is the audit's error type."""
    try:
        with LlamaServer(argv):
            yield
    except EngineLaunchError as exc:
        raise AuditError(f"{profile_id}: {exc}") from exc


def run_profile(
    manifest: dict[str, Any],
    items: list[SuiteItem],
    *,
    timeout: float = REQUEST_TIMEOUT,
) -> list[dict[str, Any]]:
    """One llama-server session, one completion per suite item."""
    profile_id = str(manifest.get("profile_id", "profile"))
    argv = list(manifest.get("argv") or [])
    if not argv:
        raise AuditError(f"{profile_id}: manifest has no argv")
    port = flag_value(argv, "--port")
    if port is None:
        raise AuditError(f"{profile_id}: argv has no --port")
    host = flag_value(argv, "--host") or "127.0.0.1"
    url = f"http://{host}:{port}/completion"
    sampling = manifest.get("sampling") or {}
    payload = {
        "prompt": None,
        "n_predict": int(sampling.get("max_tokens", 512)),
        "temperature": float(sampling.get("temperature", 0.0)),
        "seed": int(sampling.get("seed", 0)),
        "stream": False,
    }
    cells: list[dict[str, Any]] = []
    with _engine_session(argv, profile_id):
        for item in items:
            request = dict(payload, prompt=item.prompt)
            try:
                response = httpx.post(url, json=request, timeout=timeout)
                response.raise_for_status()
                body = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                raise AuditError(
                    f"{profile_id}: item {item.id} did not complete: {exc}"
                ) from exc
            content = body.get("content")
            if not isinstance(content, str):
                raise AuditError(
                    f"{profile_id}: item {item.id} response has no content string"
                )
            timings = body.get("timings") or {}
            tps = timings.get("predicted_per_second")
            if not isinstance(tps, (int, float)) or tps < 0:
                raise AuditError(
                    f"{profile_id}: item {item.id} has no timings.predicted_per_second"
                )
            answer = extract_answer(content)
            cells.append(
                {
                    "profile_id": profile_id,
                    "item_id": item.id,
                    "answer": answer,
                    "correct": answers_match(answer, item.answer),
                    "tps": round(float(tps), 3),
                    "output_sha": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                }
            )
    return cells


# ---------------------------------------------------------------------------
# KLD
# ---------------------------------------------------------------------------


def measure_kld(
    manifests: dict[str, dict[str, Any]],
    full_id: str,
    skipped_id: str,
    text_path: Path,
    out_dir: Path,
    *,
    timeout: float = REQUEST_TIMEOUT,
) -> KldResult:
    """Two llama-perplexity passes, or an honest reason why there is no number."""
    full = manifests[full_id]
    skipped = manifests[skipped_id]
    full_model = str(full.get("model"))
    skipped_model = str(skipped.get("model"))
    full_ppl = str(full.get("perplexity_bin") or "")
    skipped_ppl = str(skipped.get("perplexity_bin") or full_ppl)
    if not full_ppl or not skipped_ppl:
        return KldResult(None, "no perplexity binary recorded", "")

    full_meta = read_gguf_meta(_fs(full_model), full_model)
    skipped_meta = read_gguf_meta(_fs(skipped_model), skipped_model)
    vocabulary = {
        "full": {
            "size": full_meta.vocab_size,
            "tokenizer_sha256": full_meta.tokenizer_sha256,
        },
        "skipped": {
            "size": skipped_meta.vocab_size,
            "tokenizer_sha256": skipped_meta.tokenizer_sha256,
        },
    }
    mismatch = tokenizer_mismatch(full_meta, skipped_meta)
    if mismatch is not None:
        return KldResult(None, mismatch, "")
    if full_meta.vocab_size is None:
        return KldResult(
            None, "vocabulary size is unavailable; cannot validate saved logits", ""
        )

    try:
        text_sha = hashlib.sha256(text_path.read_bytes()).hexdigest()
    except OSError as exc:
        return KldResult(None, f"cannot read KLD text {text_path}: {exc}", "")

    base_path = out_dir / "kld-base.logits"
    pass_one = [
        full_ppl,
        "-m",
        full_model,
        "-f",
        str(text_path),
        "-c",
        str(KLD_N_CTX),
        "--save-all-logits",
        str(base_path),
    ]
    _append_overrides(pass_one, full)
    pass_two = [
        skipped_ppl,
        "-m",
        skipped_model,
        "-f",
        str(text_path),
        "-c",
        str(KLD_N_CTX),
        "--kl-divergence",
        "--kl-divergence-base",
        str(base_path),
    ]
    # The other pass of the pair has to run the same routing the suite ran;
    # without the override llama-perplexity would compare full routing to itself.
    _append_overrides(pass_two, skipped)
    log_parts: list[str] = []

    first = _run_perplexity(pass_one, timeout)
    log_parts.append(f"$ {shlex.join(pass_one)}\n{first.text}")
    if first.code != 0:
        return KldResult(
            None,
            f"base-logits pass exited {first.code}: {_tail(first.text)}",
            "\n".join(log_parts),
        )
    try:
        n_ctx, n_vocab, n_chunk = read_logits_header(base_path)
    except AuditError as exc:
        return KldResult(None, str(exc), "\n".join(log_parts))
    if n_ctx != KLD_N_CTX:
        return KldResult(
            None,
            f"base logits were written at n_ctx {n_ctx}, not {KLD_N_CTX}",
            "\n".join(log_parts),
        )
    if n_vocab != full_meta.vocab_size:
        return KldResult(
            None,
            f"base logits n_vocab {n_vocab} does not match the GGUF "
            f"vocabulary {full_meta.vocab_size}",
            "\n".join(log_parts),
        )
    if n_chunk <= 0:
        return KldResult(None, "base logits contain no chunks", "\n".join(log_parts))

    second = _run_perplexity(pass_two, timeout)
    log_parts.append(f"$ {shlex.join(pass_two)}\n{second.text}")
    if second.code != 0:
        return KldResult(
            None,
            f"KLD pass exited {second.code}: {_tail(second.text)}",
            "\n".join(log_parts),
        )
    parsed = parse_kld_line(second.stdout)
    if parsed is None:
        return KldResult(
            None,
            "llama-perplexity printed no 'Mean    KLD:' line on stdout",
            "\n".join(log_parts),
        )
    mean, sigma = parsed
    block = {
        "mean": round(mean, 6),
        "sigma": round(sigma, 6),
        "text_sha": text_sha,
        "method": KLD_METHOD,
        "n_ctx": KLD_N_CTX,
        "base_profile": full_id,
        "base_logits": base_path.name,
        "vocabulary": vocabulary,
    }
    return KldResult(block, None, "\n".join(log_parts))


@dataclass(frozen=True)
class _ProcessOutput:
    code: int
    stdout: str
    stderr: str

    @property
    def text(self) -> str:
        return self.stdout + self.stderr


def _append_overrides(argv: list[str], manifest: dict[str, Any]) -> None:
    for key, value in (manifest.get("overrides") or {}).items():
        argv.extend(["--override-kv", f"{key}=int:{value}"])


def _run_perplexity(argv: list[str], timeout: float) -> _ProcessOutput:
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AuditError(f"cannot run {argv[0]}: {exc}") from exc
    return _ProcessOutput(proc.returncode, proc.stdout or "", proc.stderr or "")


def _tail(text: str, limit: int = 240) -> str:
    compact = " ".join(text.split())
    return compact[-limit:]


# ---------------------------------------------------------------------------
# Receipt assembly
# ---------------------------------------------------------------------------


def audit_claim(
    claim_path: str | Path,
    *,
    out_dir: str | Path = "receipts",
    suite_path: str | Path | None = None,
    kld_text_path: str | Path | None = None,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    request_timeout: float = REQUEST_TIMEOUT,
) -> AuditResult:
    """Measure a claim and write its receipt; the one command in the happy path."""
    claim = load_claim(claim_path)
    plan = resolve_plan(claim)
    manifests = {
        profile_id: manifest.model_dump(mode="json")
        for profile_id, manifest in plan.manifests.items()
    }
    full_id = plan.full.profile_id
    skipped_id = plan.skipped.profile_id

    suite_ref = str(suite_path or claim.suite or "")
    if not suite_ref:
        raise AuditError(
            "claim does not name a suite; set suite: or pass --suite <file.jsonl>"
        )
    suite_file = _fs(suite_ref)
    if not suite_file.is_file():
        raise AuditError(f"missing suite: {suite_ref}")
    suite_sha, items = load_suite(suite_file)

    receipt_dir = _fs(out_dir) / claim.id
    receipt_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    full_cells = run_profile(
        manifests[full_id], items, timeout=request_timeout
    )
    tps_full = _median_tps(full_cells)
    lines.append(
        f"[{full_id}] server up   {len(full_cells)}/{len(items)} items   "
        f"median {tps_full:.1f} tok/s"
    )

    kld_ref = str(kld_text_path or claim.kld_text or "")
    if kld_ref:
        text_file = _fs(kld_ref)
        if not text_file.is_file():
            raise AuditError(f"missing kld text: {kld_ref}")
        kld_result = measure_kld(
            manifests,
            full_id,
            skipped_id,
            text_file,
            receipt_dir,
            timeout=request_timeout,
        )
    else:
        kld_result = KldResult(None, "claim does not name kld_text", "")
    if kld_result.block is not None:
        block = kld_result.block
        lines.append(
            f"[kld] llama-perplexity -c {KLD_N_CTX}: mean {block['mean']:.4f} "
            f"± {block['sigma']:.4f} (1 SE)"
        )
    else:
        lines.append(f"[kld] unavailable: {kld_result.reason}")

    skipped_cells = run_profile(
        manifests[skipped_id], items, timeout=request_timeout
    )
    tps_skipped = _median_tps(skipped_cells)
    lines.append(
        f"[{skipped_id}] server up   {len(skipped_cells)}/{len(items)} items   "
        f"median {tps_skipped:.1f} tok/s"
    )

    cells = full_cells + skipped_cells
    full_by_item = {cell["item_id"]: cell for cell in full_cells}
    skipped_by_item = {cell["item_id"]: cell for cell in skipped_cells}
    pairs = [
        (
            bool(full_by_item[item.id]["correct"]),
            bool(skipped_by_item[item.id]["correct"]),
        )
        for item in items
        if item.id in full_by_item and item.id in skipped_by_item
    ]
    fidelity = fidelity_block(
        len(items), pairs, resamples=resamples, seed=seed
    )
    comparable = manifests_comparable(manifests)
    verdict, reasons = decide_verdict(
        fidelity, items=len(items), comparable=comparable
    )

    document: dict[str, Any] = {
        "schema": SCHEMA,
        "claim": {
            "id": plan.claim_id,
            "source_url": plan.source_url,
            "claimed_tps": plan.claimed_tps,
            "claimed_settings": plan.claimed_settings,
        },
        "suite": {
            "path": suite_ref,
            "sha256": suite_sha,
            "items": [
                {"id": item.id, "prompt": item.prompt, "answer": item.answer}
                for item in items
            ],
        },
        "manifest": manifests,
        "cells": cells,
        "fidelity": fidelity,
        "kld": kld_result.block,
        "kld_reason": kld_result.reason,
        "speed": speed_block(full_cells, skipped_cells),
        "verdict": verdict,
        "reasons": reasons,
    }

    json_path, markdown_path = write_receipt_files(
        document, receipt_dir, cells, kld_result.log
    )
    lines.append(f"verdict {verdict}: {reasons[0] if reasons else ''}".rstrip())
    lines.append(f"wrote {_display_path(markdown_path)}")
    return AuditResult(
        document=document,
        json_path=json_path,
        markdown_path=markdown_path,
        lines=lines,
    )


def write_receipt_files(
    document: dict[str, Any],
    directory: str | Path,
    cells: list[dict[str, Any]],
    kld_log: str,
) -> tuple[Path, Path]:
    """Write the four artifacts; Markdown comes only from the document."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "receipt.json"
    json_path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    markdown_path = target / "receipt.md"
    markdown_path.write_text(render_markdown(document), encoding="utf-8")
    (target / "cells.jsonl").write_text(
        "".join(json.dumps(cell, ensure_ascii=False) + "\n" for cell in cells),
        encoding="utf-8",
    )
    (target / "kld.log").write_text(kld_log, encoding="utf-8")
    return json_path, markdown_path


def _median_tps(cells: list[dict[str, Any]]) -> float:
    if not cells:
        raise AuditError("no cells recorded")
    return median_tps(cells)


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


def replay_receipt(
    document: dict[str, Any],
    *,
    profile: str | None = None,
    request_timeout: float = REQUEST_TIMEOUT,
) -> tuple[str, str]:
    """Re-run one profile and compare output hashes; ``(MATCH|DRIFT, message)``."""
    manifests = document.get("manifest") or {}
    if not isinstance(manifests, dict) or not manifests:
        raise AuditError("receipt has no manifests")

    checked_engines: set[str] = set()
    for profile_id, manifest in manifests.items():
        identity = manifest.get("identity") or {}
        shards = identity.get("shards") or []
        if not shards:
            return "DRIFT", f"{profile_id}: receipt records no model shards"
        pairs: list[tuple[str, Path]] = []
        for shard in shards:
            path = _fs(str(shard.get("path", "")))
            if not path.is_file():
                return "DRIFT", f"{profile_id}: model shard is missing: {shard.get('path')}"
            pairs.append((str(shard.get("path", "")), path))
        current = fingerprint_shards(pairs)
        if current.digest != identity.get("digest"):
            return "DRIFT", f"model fingerprint changed for {profile_id}"
        engine_bin = str(manifest.get("engine_bin") or "")
        if engine_bin and engine_bin not in checked_engines:
            if not Path(engine_bin).is_file():
                return "DRIFT", f"engine binary is missing: {engine_bin}"
            build = probe_build(engine_bin)
            if build != manifest.get("engine_build"):
                return (
                    "DRIFT",
                    f"engine build changed for {profile_id}: "
                    f"{manifest.get('engine_build')} -> {build}",
                )
            checked_engines.add(engine_bin)

    full_id = next(
        (pid for pid, manifest in manifests.items() if manifest.get("kind") == "full"),
        None,
    )
    target = profile or full_id
    if target is None:
        raise AuditError("receipt has no full profile; pass --profile <id>")
    if target not in manifests:
        raise AuditError(f"receipt has no profile named {target!r}")

    suite = document.get("suite") or {}
    items = [
        SuiteItem(
            id=str(item["id"]),
            prompt=str(item["prompt"]),
            answer=str(item["answer"]),
        )
        for item in suite.get("items") or []
    ]
    if not items:
        raise AuditError("receipt has no suite items to replay")

    manifest = manifests[target]
    argv = _with_fresh_port(list(manifest.get("argv") or []), target)
    rerun = run_profile(
        {
            "profile_id": target,
            "argv": argv,
            "sampling": manifest.get("sampling") or {},
        },
        items,
        timeout=request_timeout,
    )
    stored = {
        cell["item_id"]: cell
        for cell in document.get("cells") or []
        if cell.get("profile_id") == target
    }
    if len(stored) != len(items):
        return (
            "DRIFT",
            f"{target}: receipt has {len(stored)} cells for {len(items)} suite items",
        )
    for cell in rerun:
        previous = stored.get(cell["item_id"])
        if previous is None:
            return "DRIFT", f"{target}: replay produced unknown cell {cell['item_id']}"
        if previous.get("output_sha") != cell["output_sha"]:
            return "DRIFT", f"cell {target}/{cell['item_id']} output changed"
    return "MATCH", f"{target}: {len(rerun)}/{len(items)} cells reproduced"


def _with_fresh_port(argv: list[str], profile_id: str) -> list[str]:
    if not argv:
        raise AuditError(f"{profile_id}: manifest has no argv")
    result = list(argv)
    for index, token in enumerate(result):
        if token == "--port":
            if index + 1 >= len(result):
                raise AuditError(f"{profile_id}: --port has no value")
            result[index + 1] = str(free_port())
            return result
        if token.startswith("--port="):
            result[index] = f"--port={free_port()}"
            return result
    raise AuditError(f"{profile_id}: argv has no --port")


def _fs(raw: str | Path) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else Path.cwd() / path


def _display_path(path: Path) -> str:
    """Print the receipt path the way the user will type it back.

    ``--out`` is resolved to an absolute path so the audit can run from any
    directory, but echoing the absolute path buries the useful part in the
    caller's home directory. Relative is used when the file sits under the
    current directory, absolute otherwise.
    """
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)
