"""Unit tests for the m1 pair and manifest work.

Everything here runs without a GPU, a checkpoint, or llama.cpp: GGUF fixtures
are metadata-only headers written by the ``gguf`` writer, and the engine is
``tests/fake_llamacpp.py``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import gguf
import httpx
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from routereceipt.audit import (
    AuditError,
    load_suite,
    parse_kld_line,
    read_logits_header,
    replay_receipt,
    tokenizer_mismatch,
)
from routereceipt.claim import (
    Claim,
    ClaimError,
    PlanError,
    fingerprint_shards,
    load_claim,
    read_gguf_meta,
    resolve_plan,
)
from routereceipt.cli import app
from routereceipt.engine import (
    EngineLaunchError,
    LlamaServer,
    free_port,
    probe_build,
)
from routereceipt.receipt import (
    answers_match,
    decide_verdict,
    extract_answer,
    fidelity_block,
    load_document,
    normalize_answer,
    plan_document,
    render_markdown,
    render_plan,
    verify_integrity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_ENGINE = Path(__file__).resolve().parent / "fake_llamacpp.py"
EXAMPLE_CLAIM = REPO_ROOT / "examples" / "flash-next-22tps.yaml"
SMOKE_SUITE = REPO_ROOT / "suites" / "smoke.jsonl"
KLD_TEXT = REPO_ROOT / "suites" / "kld.txt"


def write_gguf(
    path: Path,
    *,
    arch: str = "qwen3next",
    experts: int | None = 6,
    total: int | None = 384,
    array_used: bool = False,
    name: str = "fixture",
    vocab: int = 151936,
) -> Path:
    """Write a zero-tensor GGUF header; enough for metadata and fingerprinting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_name(name)
    if total is not None:
        writer.add_expert_count(total)
    if array_used:
        writer.add_array(f"{arch}.expert_used_count", [experts or 1, experts or 1])
    elif experts is not None:
        writer.add_expert_used_count(experts)
    writer.add_vocab_size(vocab)
    writer.add_tokenizer_model("gpt2")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    writer.close()
    return path


def profile(
    model: Path,
    *,
    shards: list[Path] | None = None,
    overrides: dict[str, int] | None = None,
    engine: Path | str = FAKE_ENGINE,
    perplexity: Path | str | None = None,
    args: tuple[str, ...] | None = ("-ngl", "99"),
) -> dict[str, object]:
    data: dict[str, object] = {
        "model": str(model),
        "engine_bin": str(engine),
        "perplexity_bin": str(perplexity or engine),
    }
    if shards is not None:
        data["shards"] = [str(shard) for shard in shards]
    if overrides is not None:
        data["overrides"] = overrides
    if args is not None:
        data["engine_args"] = list(args)
    return data


def claim(full: dict[str, object], skipped: dict[str, object], **extra: object) -> dict:
    data: dict[str, object] = {
        "id": "test-claim",
        "source_url": "https://example.com/post",
        "claimed_tps": 22.0,
        "full": full,
        "skipped": skipped,
    }
    data.update(extra)
    return data


def valid_pair(
    root: Path, *, experts: int = 6, arch: str = "qwen3next", array_used: bool = False
) -> tuple[Path, dict[str, object], dict[str, object]]:
    model = write_gguf(
        root / "models" / "full.gguf", arch=arch, experts=experts, array_used=array_used
    )
    override = {"overrides": {f"{arch}.expert_used_count": experts - 2}}
    return model, profile(model), override


def parse(data: dict) -> Claim:
    return Claim.model_validate(data)


def plan_error(data: dict) -> str:
    with pytest.raises(PlanError) as info:
        resolve_plan(parse(data))
    return str(info.value)


def invoke(*args: str) -> tuple[int, str]:
    result = CliRunner(mix_stderr=False).invoke(app, list(args))
    return result.exit_code, (result.stdout or "") + (result.stderr or "")


def write_claim_file(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


class TestClaimSchema:
    def test_loads_a_valid_claim(self, tmp_path: Path) -> None:
        _, full, skipped = valid_pair(tmp_path)
        path = write_claim_file(tmp_path / "claim.yaml", claim(full, skipped))

        loaded = load_claim(path)

        assert loaded.id == "test-claim"
        assert loaded.claimed_tps == 22.0
        assert loaded.skipped.overrides == {"qwen3next.expert_used_count": 4}

    def test_rejects_an_unknown_field(self, tmp_path: Path) -> None:
        _, full, skipped = valid_pair(tmp_path)
        data = claim(full, skipped, claimed_tokens=12)
        path = write_claim_file(tmp_path / "claim.yaml", data)

        with pytest.raises(ClaimError) as info:
            load_claim(path)

        assert "claimed_tokens" in str(info.value)

    def test_rejects_a_missing_source_url(self, tmp_path: Path) -> None:
        _, full, skipped = valid_pair(tmp_path)
        data = claim(full, skipped)
        del data["source_url"]

        with pytest.raises(ValidationError) as info:
            parse(data)

        assert "source_url" in str(info.value)

    def test_rejects_an_id_that_is_not_slug_shaped(self, tmp_path: Path) -> None:
        _, full, skipped = valid_pair(tmp_path)

        with pytest.raises(ValidationError):
            parse(claim(full, skipped, id="Flash Next!"))

    def test_rejects_a_non_positive_claimed_rate(self, tmp_path: Path) -> None:
        _, full, skipped = valid_pair(tmp_path)

        with pytest.raises(ValidationError):
            parse(claim(full, skipped, claimed_tps=0))

    def test_rejects_a_non_mapping_document(self, tmp_path: Path) -> None:
        path = tmp_path / "claim.yaml"
        path.write_text("- not\n- a mapping\n", encoding="utf-8")

        with pytest.raises(ClaimError) as info:
            load_claim(path)

        assert "mapping" in str(info.value)

    def test_reports_a_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ClaimError) as info:
            load_claim(tmp_path / "absent.yaml")

        assert "cannot read claim" in str(info.value)

    def test_rejects_a_claim_that_is_not_utf8(self, tmp_path: Path) -> None:
        path = tmp_path / "claim.yaml"
        path.write_bytes(b"id: probe\nsource_url: https://example.com/\xff\n")

        with pytest.raises(ClaimError) as info:
            load_claim(path)

        assert "not UTF-8" in str(info.value)


class TestGGUFMetadata:
    def test_reads_architecture_from_the_header(self, tmp_path: Path) -> None:
        qwen = write_gguf(tmp_path / "qwen.gguf", arch="qwen3next")
        deepseek = write_gguf(tmp_path / "deepseek.gguf", arch="deepseek2")

        assert read_gguf_meta(qwen).arch == "qwen3next"
        assert read_gguf_meta(deepseek).arch == "deepseek2"

    def test_reads_scalar_routing_widths(self, tmp_path: Path) -> None:
        meta = read_gguf_meta(write_gguf(tmp_path / "model.gguf", experts=6, total=384))

        assert meta.expert_used_count == 6
        assert meta.expert_count == 384
        assert meta.used_count_is_array is False

    def test_flags_an_array_valued_used_count(self, tmp_path: Path) -> None:
        meta = read_gguf_meta(
            write_gguf(tmp_path / "model.gguf", experts=6, array_used=True)
        )

        assert meta.used_count_is_array is True
        assert meta.expert_used_count is None

    def test_reports_a_missing_used_count(self, tmp_path: Path) -> None:
        meta = read_gguf_meta(write_gguf(tmp_path / "model.gguf", experts=None))

        assert meta.expert_used_count is None
        assert meta.used_count_is_array is False

    def test_rejects_a_file_that_is_not_gguf(self, tmp_path: Path) -> None:
        junk = tmp_path / "model.gguf"
        junk.write_bytes(b"definitely not a gguf")

        with pytest.raises(PlanError) as info:
            read_gguf_meta(junk)

        assert "not a readable GGUF" in str(info.value)


class TestShardFingerprint:
    def test_digest_is_stable_and_hex(self, tmp_path: Path) -> None:
        model = write_gguf(tmp_path / "model.gguf")
        shards = [(str(model), model)]

        first = fingerprint_shards(shards)
        second = fingerprint_shards(shards)

        assert first.digest == second.digest
        assert re.fullmatch(r"[0-9a-f]{64}", first.digest)
        assert first.shards[0].size == model.stat().st_size
        assert "head 8MiB" in first.method

    def test_digest_changes_with_content(self, tmp_path: Path) -> None:
        model = write_gguf(tmp_path / "model.gguf")
        before = fingerprint_shards([(str(model), model)]).digest
        with model.open("r+b") as handle:
            handle.seek(10)
            handle.write(b"\xff")
        after = fingerprint_shards([(str(model), model)]).digest

        assert before != after

    def test_hashes_only_head_and_tail(self, tmp_path: Path) -> None:
        model = tmp_path / "big.gguf"
        model.write_bytes(b"\x00" * (17 * 1024 * 1024))
        before = fingerprint_shards([(str(model), model)]).digest

        # 8 MiB + 4 KiB sits between the head and the tail window.
        with model.open("r+b") as handle:
            handle.seek(8 * 1024 * 1024 + 4096)
            handle.write(b"\xff")
        middle_changed = fingerprint_shards([(str(model), model)]).digest

        with model.open("r+b") as handle:
            handle.seek(0)
            handle.write(b"\xff")
        head_changed = fingerprint_shards([(str(model), model)]).digest

        assert middle_changed == before
        assert head_changed != before

    def test_combines_every_shard(self, tmp_path: Path) -> None:
        one = write_gguf(tmp_path / "one.gguf")
        two = write_gguf(tmp_path / "two.gguf", name="second")
        both = fingerprint_shards([(str(one), one), (str(two), two)])
        single = fingerprint_shards([(str(one), one)])

        assert len(both.shards) == 2
        assert both.digest != single.digest


class TestProfileResolution:
    def test_full_profile_reads_arch_and_original(self, tmp_path: Path) -> None:
        _, full, skipped = valid_pair(tmp_path)

        plan = resolve_plan(parse(claim(full, skipped)))

        assert plan.full.arch == "qwen3next"
        assert plan.full.expert_used_count == 6
        assert plan.full.expert_count == 384
        assert plan.full.overrides == {}
        assert plan.full.model == plan.skipped.model

    def test_same_model_override_lowers_routing(self, tmp_path: Path) -> None:
        _, full, skipped = valid_pair(tmp_path)

        plan = resolve_plan(parse(claim(full, skipped)))

        assert plan.skipped.overrides == {"qwen3next.expert_used_count": 4}
        assert plan.skipped.expert_used_count == 6
        assert "--override-kv" in plan.skipped.argv
        assert "qwen3next.expert_used_count=int:4" in plan.skipped.argv
        assert plan.skipped.engine_args == plan.full.engine_args
        assert plan.skipped.sampling == {
            "temperature": 0.0,
            "seed": 0,
            "max_tokens": 512,
        }

    def test_reap_pruned_model_resolves_without_override(self, tmp_path: Path) -> None:
        _, full, _ = valid_pair(tmp_path)
        pruned = write_gguf(tmp_path / "models" / "reap.gguf", experts=4)

        plan = resolve_plan(parse(claim(full, {"model": str(pruned)})))

        assert plan.skipped.model == str(pruned)
        assert plan.skipped.overrides == {}
        assert plan.skipped.expert_used_count == 4
        assert plan.skipped.identity.digest != plan.full.identity.digest
        assert "--override-kv" not in plan.skipped.argv

    def test_identical_profiles_are_rejected(self, tmp_path: Path) -> None:
        _, full, _ = valid_pair(tmp_path)

        message = plan_error(claim(full, {}))

        assert "identical to full routing" in message
        assert "qwen3next.expert_used_count" in message

    @pytest.mark.parametrize("value", [6, 8])
    def test_override_must_be_strictly_lower(self, tmp_path: Path, value: int) -> None:
        _, full, _ = valid_pair(tmp_path)

        message = plan_error(claim(full, {"overrides": {"qwen3next.expert_used_count": value}}))

        assert "not strictly below" in message

    @pytest.mark.parametrize("value", [0, -1])
    def test_override_must_be_positive(self, tmp_path: Path, value: int) -> None:
        _, full, _ = valid_pair(tmp_path)

        message = plan_error(claim(full, {"overrides": {"qwen3next.expert_used_count": value}}))

        assert "positive integer" in message

    def test_override_key_must_match_the_arch(self, tmp_path: Path) -> None:
        _, full, _ = valid_pair(tmp_path)

        message = plan_error(claim(full, {"overrides": {"llama.expert_used_count": 4}}))

        assert "does not match the model architecture" in message
        assert "qwen3next.expert_used_count" in message

    def test_other_override_keys_are_rejected(self, tmp_path: Path) -> None:
        _, full, _ = valid_pair(tmp_path)

        message = plan_error(claim(full, {"overrides": {"qwen3next.expert_count": 4}}))

        assert "unsupported override key" in message

    def test_array_valued_override_is_rejected(self, tmp_path: Path) -> None:
        _, full, skipped = valid_pair(tmp_path, array_used=True)

        message = plan_error(claim(full, skipped))

        assert "array-valued" in message
        assert "ignores --override-kv" in message

    def test_missing_used_count_is_rejected(self, tmp_path: Path) -> None:
        model = write_gguf(tmp_path / "models" / "full.gguf", experts=None)
        full = profile(model)

        message = plan_error(claim(full, {"overrides": {"qwen3next.expert_used_count": 4}}))

        assert "missing qwen3next.expert_used_count" in message

    def test_missing_shard_is_rejected(self, tmp_path: Path) -> None:
        model = write_gguf(tmp_path / "models" / "full.gguf")
        absent = tmp_path / "models" / "full-00002-of-00002.gguf"
        full = profile(model, shards=[model, absent])

        message = plan_error(claim(full, {"overrides": {"qwen3next.expert_used_count": 4}}))

        assert "missing shard" in message
        assert str(absent) in message

    def test_missing_model_is_rejected(self, tmp_path: Path) -> None:
        absent = tmp_path / "models" / "nope.gguf"

        message = plan_error(claim(profile(absent), {"model": str(absent)}))

        assert "missing shard" in message

    def test_model_must_be_listed_in_shards(self, tmp_path: Path) -> None:
        model = write_gguf(tmp_path / "models" / "full.gguf")
        other = write_gguf(tmp_path / "models" / "other.gguf")
        full = profile(model, shards=[other])

        message = plan_error(claim(full, {"overrides": {"qwen3next.expert_used_count": 4}}))

        assert "is not listed in full.shards" in message

    def test_skipped_shards_require_a_model(self, tmp_path: Path) -> None:
        model, full, skipped = valid_pair(tmp_path)
        skipped["shards"] = [str(model)]

        message = plan_error(claim(full, skipped))

        assert "skipped.shards requires skipped.model" in message

    def test_skipped_arch_must_match(self, tmp_path: Path) -> None:
        _, full, _ = valid_pair(tmp_path)
        other = write_gguf(tmp_path / "models" / "other.gguf", arch="deepseek2")

        message = plan_error(claim(full, {"model": str(other)}))

        assert "does not match the full profile" in message

    def test_missing_engine_binary_is_rejected(self, tmp_path: Path) -> None:
        model, _, skipped = valid_pair(tmp_path)
        full = profile(model, engine=tmp_path / "bin" / "llama-server")

        message = plan_error(claim(full, skipped))

        assert "missing engine binary" in message

    def test_missing_perplexity_binary_is_rejected(self, tmp_path: Path) -> None:
        model, _, skipped = valid_pair(tmp_path)
        full = profile(model, perplexity=tmp_path / "bin" / "llama-perplexity")

        message = plan_error(claim(full, skipped))

        assert "missing perplexity binary" in message

    def test_non_executable_engine_is_rejected(self, tmp_path: Path) -> None:
        model, _, skipped = valid_pair(tmp_path)
        stub = tmp_path / "bin" / "llama-server"
        stub.parent.mkdir()
        stub.write_text("#!/bin/sh\n", encoding="utf-8")
        stub.chmod(0o644)
        full = profile(model, engine=stub)

        message = plan_error(claim(full, skipped))

        assert "not executable" in message

    def test_full_profile_requires_engine_bin(self, tmp_path: Path) -> None:
        model = write_gguf(tmp_path / "models" / "full.gguf")
        full = {"model": str(model), "perplexity_bin": str(FAKE_ENGINE)}

        message = plan_error(
            claim(full, {"overrides": {"qwen3next.expert_used_count": 4}})
        )

        assert "requires engine_bin" in message

    def test_duplicate_profile_ids_are_rejected(self, tmp_path: Path) -> None:
        _, full, skipped = valid_pair(tmp_path)
        full["id"] = "same"
        skipped["id"] = "same"

        message = plan_error(claim(full, skipped))

        assert "distinct ids" in message

    def test_engine_args_are_inherited_and_override_appended(self, tmp_path: Path) -> None:
        _, full, skipped = valid_pair(tmp_path)

        plan = resolve_plan(parse(claim(full, skipped)))

        assert plan.skipped.engine_args == ["-ngl", "99"]
        assert plan.skipped.argv[-2:] == [
            "--override-kv",
            "qwen3next.expert_used_count=int:4",
        ]


class TestEngineAdapter:
    def test_probe_build_reads_the_commit(self) -> None:
        assert probe_build(FAKE_ENGINE) == "deadbee"

    def test_probe_build_tolerates_a_missing_binary(self, tmp_path: Path) -> None:
        assert probe_build(tmp_path / "nope") == "unreported"

    def test_launch_serves_health_then_stops(self, tmp_path: Path) -> None:
        model = write_gguf(tmp_path / "model.gguf")
        port = free_port()
        server = LlamaServer(
            [
                str(FAKE_ENGINE),
                "-m",
                str(model),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            ready_timeout=20,
        )

        server.start()
        pid = server.pid
        try:
            response = httpx.get(f"http://127.0.0.1:{port}/health", timeout=2)
            assert response.status_code == 200
            assert response.json() == {"status": "ok"}
            assert pid is not None
        finally:
            server.stop()

        assert server.pid is None
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)

    def test_failed_launch_is_reported(self, tmp_path: Path) -> None:
        server = LlamaServer(
            [
                str(FAKE_ENGINE),
                "-m",
                str(tmp_path / "absent.gguf"),
                "--host",
                "127.0.0.1",
                "--port",
                str(free_port()),
            ],
            ready_timeout=20,
        )

        with pytest.raises(EngineLaunchError) as info:
            server.start()

        assert "exited before serving" in str(info.value)
        assert "failed to load model" in str(info.value)
        assert server.pid is None

    def test_forced_exit_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ROUTERECEIPT_FAKE_EXIT", "3")
        model = write_gguf(tmp_path / "model.gguf")
        server = LlamaServer(
            [
                str(FAKE_ENGINE),
                "-m",
                str(model),
                "--host",
                "127.0.0.1",
                "--port",
                str(free_port()),
            ],
            ready_timeout=20,
        )

        with pytest.raises(EngineLaunchError) as info:
            server.start()

        assert "exit 3" in str(info.value)

    def test_argv_without_a_port_is_rejected(self, tmp_path: Path) -> None:
        model = write_gguf(tmp_path / "model.gguf")
        server = LlamaServer([str(FAKE_ENGINE), "-m", str(model)], ready_timeout=5)

        with pytest.raises(EngineLaunchError) as info:
            server.start()

        assert "missing --port" in str(info.value)

    def test_unexecutable_binary_is_reported(self) -> None:
        server = LlamaServer(["/nonexistent/llama-server"], ready_timeout=5)

        with pytest.raises(EngineLaunchError) as info:
            server.start()

        assert "cannot execute" in str(info.value)

    def test_stop_is_idempotent(self, tmp_path: Path) -> None:
        model = write_gguf(tmp_path / "model.gguf")
        server = LlamaServer(
            [
                str(FAKE_ENGINE),
                "-m",
                str(model),
                "--host",
                "127.0.0.1",
                "--port",
                str(free_port()),
            ],
            ready_timeout=20,
        )
        server.start()

        server.stop()
        server.stop()

        assert server.pid is None


class TestPlanCommand:
    def test_prints_both_manifests(self, tmp_path: Path) -> None:
        _, full, skipped = valid_pair(tmp_path)
        path = write_claim_file(tmp_path / "claim.yaml", claim(full, skipped))

        code, output = invoke("plan", "--claim", str(path))

        assert code == 0
        assert "claim    test-claim   claimed 22.0 tok/s" in output
        assert "arch qwen3next" in output
        assert "experts 6/384" in output
        assert "experts 6 -> 4 of 384" in output
        assert "engine build deadbee" in output
        assert "argv" in output
        assert "--override-kv qwen3next.expert_used_count=int:4" in output
        assert output.count("same model") >= 1

    def test_full_hash_widens_the_fingerprint(self, tmp_path: Path) -> None:
        _, full, skipped = valid_pair(tmp_path)
        path = write_claim_file(tmp_path / "claim.yaml", claim(full, skipped))

        _, short = invoke("plan", "--claim", str(path))
        _, wide = invoke("plan", "--claim", str(path), "--full-hash")

        short_digests = re.findall(r"fprint ([0-9a-f]+)", short)
        wide_digests = re.findall(r"fprint ([0-9a-f]+)", wide)
        assert {len(digest) for digest in short_digests} == {12}
        assert {len(digest) for digest in wide_digests} == {64}

    def test_missing_claim_option_exits_2(self) -> None:
        code, output = invoke("plan")

        assert code == 2
        assert "--claim" in output

    @pytest.mark.parametrize(
        ("mutate", "expected"),
        [
            (lambda full, skipped: skipped.update(overrides={}), "identical to full routing"),
            (
                lambda full, skipped: skipped.update(
                    overrides={"qwen3next.expert_used_count": 6}
                ),
                "not strictly below",
            ),
            (
                lambda full, skipped: full.update(
                    shards=[full["model"], str(Path(full["model"]).with_name("gone.gguf"))]
                ),
                "missing shard",
            ),
            (
                lambda full, skipped: full.update(engine_bin="/nonexistent/llama-server"),
                "missing engine binary",
            ),
        ],
    )
    def test_documented_failures_exit_2(
        self, tmp_path: Path, mutate, expected: str
    ) -> None:
        _, full, skipped = valid_pair(tmp_path)
        mutate(full, skipped)
        path = write_claim_file(tmp_path / "claim.yaml", claim(full, skipped))

        code, output = invoke("plan", "--claim", str(path))

        assert code == 2
        assert expected in output
        assert "error:" in output

    def test_array_valued_override_exits_2(self, tmp_path: Path) -> None:
        _, full, skipped = valid_pair(tmp_path, array_used=True)
        path = write_claim_file(tmp_path / "claim.yaml", claim(full, skipped))

        code, output = invoke("plan", "--claim", str(path))

        assert code == 2
        assert "array-valued" in output

    def test_invalid_claim_exits_2(self, tmp_path: Path) -> None:
        path = tmp_path / "claim.yaml"
        path.write_text("id: [unclosed\n", encoding="utf-8")

        code, output = invoke("plan", "--claim", str(path))

        assert code == 2
        assert "invalid YAML" in output

    def test_non_utf8_claim_exits_2(self, tmp_path: Path) -> None:
        path = tmp_path / "claim.yaml"
        path.write_bytes(b"id: probe\nsource_url: https://example.com/\xff\n")

        code, output = invoke("plan", "--claim", str(path))

        assert code == 2
        assert "not UTF-8" in output
        assert "error:" in output
        assert "Traceback" not in output


class TestPlanDocument:
    def test_document_is_json_ready(self, tmp_path: Path) -> None:
        _, full, skipped = valid_pair(tmp_path)
        plan = resolve_plan(parse(claim(full, skipped)))

        document = plan_document(plan)

        assert document["schema"] == "routereceipt/v1"
        assert set(document["manifest"]) == {"full", "skipped"}
        assert document["manifest"]["skipped"]["overrides"] == {
            "qwen3next.expert_used_count": 4
        }
        json.dumps(document)

    def test_render_plan_reports_routing_delta(self, tmp_path: Path) -> None:
        _, full, skipped = valid_pair(tmp_path)
        plan = resolve_plan(parse(claim(full, skipped)))

        rendered = render_plan(plan)

        assert "6 -> 4 of 384" in rendered
        assert "engine build deadbee" in rendered
        assert "--no-webui" in rendered


class TestExampleClaim:
    def test_engine_stub_is_executable(self) -> None:
        assert os.access(FAKE_ENGINE, os.X_OK)

    def test_example_resolves(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(REPO_ROOT)

        plan = resolve_plan(load_claim(EXAMPLE_CLAIM))

        assert plan.claim_id == "flash-next-22tps"
        assert plan.full.arch == "qwen3next"
        assert plan.full.expert_used_count == 6
        assert plan.skipped.overrides == {"qwen3next.expert_used_count": 4}
        assert len(plan.full.identity.shards) == 3
        assert plan.full.engine_build == "deadbee"
        assert plan.full.model.endswith("00001-of-00003.gguf")

    def test_example_renders(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(REPO_ROOT)
        plan = resolve_plan(load_claim(EXAMPLE_CLAIM))

        rendered = render_plan(plan)

        assert "arch qwen3next" in rendered
        assert "experts 6 -> 4 of 384" in rendered
        assert "shards 3/3" in rendered


# ---------------------------------------------------------------------------
# m2: suite, grading, statistics, KLD and the receipt
# ---------------------------------------------------------------------------


def suite_subset(tmp_path: Path, count: int = 24) -> Path:
    lines = SMOKE_SUITE.read_text(encoding="utf-8").splitlines()[:count]
    path = tmp_path / f"suite-{count}.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def audit_claim_file(
    tmp_path: Path, *, count: int = 24, reap_vocab: int | None = None, kld: bool = True
) -> tuple[Path, Path]:
    """A claim that points at the fake engine and a suite copy."""
    model = write_gguf(tmp_path / "models" / "full.gguf")
    if reap_vocab is None:
        skipped: dict[str, object] = {
            "overrides": {"qwen3next.expert_used_count": 4}
        }
    else:
        pruned = write_gguf(
            tmp_path / "models" / "reap.gguf", experts=4, vocab=reap_vocab
        )
        skipped = {"model": str(pruned)}
    suite = suite_subset(tmp_path, count)
    data = claim(
        profile(model),
        skipped,
        suite=str(suite),
        kld_text=str(KLD_TEXT) if kld else None,
    )
    return write_claim_file(tmp_path / "claim.yaml", data), suite


def fake_env(
    monkeypatch: pytest.MonkeyPatch, suite: Path, mode: str = "lost"
) -> None:
    monkeypatch.setenv("ROUTERECEIPT_FAKE_SUITE", str(suite))
    monkeypatch.setenv("ROUTERECEIPT_FAKE_MODE", mode)


def run_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode: str = "lost",
    count: int = 24,
    reap_vocab: int | None = None,
) -> tuple[int, str, Path]:
    claim_path, suite = audit_claim_file(
        tmp_path, count=count, reap_vocab=reap_vocab
    )
    fake_env(monkeypatch, suite, mode)
    out = tmp_path / "out"
    code, output = invoke(
        "audit", "--claim", str(claim_path), "--out", str(out)
    )
    return code, output, out / "test-claim"


class TestAnswerGrading:
    def test_extracts_a_short_answer_from_a_line_prefix(self) -> None:
        assert extract_answer("Answer: 4") == "4"
        assert extract_answer("Final answer: Paris.") == "Paris"
        assert extract_answer("**Au**.") == "Au"

    def test_takes_the_first_non_empty_line(self) -> None:
        assert extract_answer("\n\n51\nBecause 17 * 3 = 51") == "51"

    def test_normalizes_case_space_and_punctuation(self) -> None:
        assert normalize_answer("  PARIS. ") == "paris"
        assert normalize_answer("New   York") == "new york"

    def test_exact_match_after_normalization(self) -> None:
        assert answers_match("**Paris**.", "paris")
        assert answers_match("Answer: Au", "AU")
        assert not answers_match("cactus", "cacti")
        assert not answers_match("The capital is Paris", "paris")


class TestMarkdownRendering:
    @staticmethod
    def _cells(line: str) -> int:
        """Count markdown cell separators, ignoring backslash-escaped pipes."""
        separators = 0
        escaped = False
        for character in line:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == "|":
                separators += 1
        return separators

    def test_a_backslash_before_a_pipe_keeps_the_table_columns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, _, directory = run_audit(tmp_path, monkeypatch, mode="held")
        assert code == 0
        document = load_document(directory / "receipt.json")
        document["suite"]["items"][0]["prompt"] = (
            "Name the delimiter \\| used in tables."
        )

        rendered = render_markdown(document)

        header = next(line for line in rendered.splitlines() if line.startswith("| item |"))
        row = next(line for line in rendered.splitlines() if line.startswith("| m01 |"))
        assert self._cells(row) == self._cells(header)


class TestPairedStatistics:
    def test_equal_profiles_hold(self) -> None:
        pairs = [(True, True)] * 24
        fidelity = fidelity_block(24, pairs)
        verdict, reasons = decide_verdict(
            fidelity, items=24, comparable=True
        )

        assert fidelity["delta_pp"] == 0.0
        assert fidelity["ci95"] == [0.0, 0.0]
        assert verdict == "HELD"
        assert "includes zero" in reasons[0]

    def test_six_lost_items_are_lost(self) -> None:
        pairs = [(True, index >= 6) for index in range(24)]
        fidelity = fidelity_block(24, pairs)
        verdict, _ = decide_verdict(fidelity, items=24, comparable=True)

        assert fidelity["delta_pp"] == -25.0
        assert fidelity["ci95"][1] < 0
        assert verdict == "LOST"

    def test_suite_below_sixteen_items_is_undecided(self) -> None:
        fidelity = fidelity_block(12, [(True, True)] * 12)

        verdict, reasons = decide_verdict(
            fidelity, items=12, comparable=True
        )

        assert verdict == "UNDECIDED"
        assert "at least 16" in reasons[0]

    def test_missing_pairs_are_undecided(self) -> None:
        fidelity = fidelity_block(24, [(True, True)] * 20)

        verdict, _ = decide_verdict(fidelity, items=24, comparable=True)

        assert verdict == "UNDECIDED"

    def test_incomparable_manifests_are_undecided(self) -> None:
        fidelity = fidelity_block(24, [(True, True)] * 24)

        verdict, _ = decide_verdict(fidelity, items=24, comparable=False)

        assert verdict == "UNDECIDED"

    def test_bootstrap_is_seeded_and_stable(self) -> None:
        pairs = [(True, index % 3 != 0) for index in range(24)]

        first = fidelity_block(24, pairs, seed=7)
        second = fidelity_block(24, pairs, seed=7)

        assert first == second
        assert first["bootstrap"] == {"resamples": 2000, "seed": 7}


class TestSuiteLoading:
    def test_bundled_suite_has_24_unique_items(self) -> None:
        digest, items = load_suite(SMOKE_SUITE)

        assert re.fullmatch(r"[0-9a-f]{64}", digest)
        assert len(items) == 24
        assert len({item.id for item in items}) == 24
        assert all(item.answer and item.prompt for item in items)

    def test_rejects_a_duplicate_id(self, tmp_path: Path) -> None:
        path = tmp_path / "suite.jsonl"
        path.write_text(
            '{"id": "a", "prompt": "p", "answer": "x"}\n'
            '{"id": "a", "prompt": "q", "answer": "y"}\n',
            encoding="utf-8",
        )

        with pytest.raises(AuditError) as info:
            load_suite(path)

        assert "duplicate id" in str(info.value)

    def test_rejects_malformed_json(self, tmp_path: Path) -> None:
        path = tmp_path / "suite.jsonl"
        path.write_text("{not json}\n", encoding="utf-8")

        with pytest.raises(AuditError) as info:
            load_suite(path)

        assert "line 1" in str(info.value)

    def test_rejects_an_item_without_an_answer(self, tmp_path: Path) -> None:
        path = tmp_path / "suite.jsonl"
        path.write_text('{"id": "a", "prompt": "p"}\n', encoding="utf-8")

        with pytest.raises(AuditError) as info:
            load_suite(path)

        assert "missing answer" in str(info.value)


class TestKldProtocol:
    def test_parses_the_stdout_summary_line(self) -> None:
        line = "Mean    KLD:   0.041200 ±   0.001900"

        assert parse_kld_line(line) == (0.0412, 0.0019)

    def test_a_plain_ppl_line_is_not_a_kld_line(self) -> None:
        assert parse_kld_line("Mean PPL: 8.123456 ± 0.045678") is None

    def test_fake_engine_writes_the_documented_logits_layout(
        self, tmp_path: Path
    ) -> None:
        model = write_gguf(tmp_path / "model.gguf")
        logits = tmp_path / "base.logits"

        proc = subprocess.run(
            [
                str(FAKE_ENGINE),
                "-m",
                str(model),
                "-f",
                str(KLD_TEXT),
                "-c",
                "256",
                "--save-all-logits",
                str(logits),
            ],
            capture_output=True,
            text=True,
        )

        assert proc.returncode == 0
        assert logits.read_bytes()[:8] == b"_logits_"
        assert read_logits_header(logits) == (256, 151936, 1)

    def test_kl_divergence_alone_is_refused(self, tmp_path: Path) -> None:
        model = write_gguf(tmp_path / "model.gguf")

        proc = subprocess.run(
            [
                str(FAKE_ENGINE),
                "-m",
                str(model),
                "-f",
                str(KLD_TEXT),
                "-c",
                "256",
                "--kl-divergence",
            ],
            capture_output=True,
            text=True,
        )

        assert proc.returncode == 1
        assert "--kl-divergence-base" in proc.stderr

    def test_both_flags_print_the_utf8_summary_on_stdout(
        self, tmp_path: Path
    ) -> None:
        model = write_gguf(tmp_path / "model.gguf")
        logits = tmp_path / "base.logits"
        base = [
            str(FAKE_ENGINE),
            "-m",
            str(model),
            "-f",
            str(KLD_TEXT),
            "-c",
            "256",
        ]
        subprocess.run(
            base + ["--save-all-logits", str(logits)],
            capture_output=True,
            text=True,
            check=True,
        )

        proc = subprocess.run(
            base
            + [
                "--kl-divergence",
                "--kl-divergence-base",
                str(logits),
                "--override-kv",
                "qwen3next.expert_used_count=int:4",
            ],
            capture_output=True,
            text=True,
        )

        assert proc.returncode == 0
        assert "Mean    KLD:" in proc.stdout
        assert "±" in proc.stdout
        assert parse_kld_line(proc.stdout) == (0.0412, 0.0019)

    def test_vocabulary_identity_comes_from_the_ggufs(self, tmp_path: Path) -> None:
        full = read_gguf_meta(write_gguf(tmp_path / "full.gguf"))
        same = read_gguf_meta(write_gguf(tmp_path / "same.gguf", name="other"))
        other = read_gguf_meta(
            write_gguf(tmp_path / "other.gguf", name="third", vocab=1000)
        )

        assert tokenizer_mismatch(full, same) is None
        reason = tokenizer_mismatch(full, other)
        assert reason is not None
        assert "vocabulary size differs" in reason

    def test_audit_passes_both_flags_with_one_text_and_context(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        claim_path, suite = audit_claim_file(tmp_path)
        fake_env(monkeypatch, suite, "lost")
        argv_log = tmp_path / "argv.jsonl"
        monkeypatch.setenv("ROUTERECEIPT_FAKE_ARGV_LOG", str(argv_log))

        code, _ = invoke(
            "audit",
            "--claim",
            str(claim_path),
            "--out",
            str(tmp_path / "out"),
        )

        assert code == 0
        calls = [
            json.loads(line)
            for line in argv_log.read_text(encoding="utf-8").splitlines()
        ]
        first = next(call for call in calls if "--save-all-logits" in call)
        second = next(call for call in calls if "--kl-divergence" in call)
        assert "--kl-divergence-base" in second
        assert first[first.index("-f") + 1] == second[second.index("-f") + 1]
        assert first[first.index("-c") + 1] == second[second.index("-c") + 1]
        assert first[first.index("-c") + 1] == "256"
        assert first[first.index("-m") + 1] == second[second.index("-m") + 1]
        # The skipped pass must actually skip routing, not compare full to full.
        assert "--override-kv" in second


class TestAuditCommand:
    def test_lost_fixture_writes_both_artifacts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, output, directory = run_audit(tmp_path, monkeypatch, mode="lost")

        assert code == 0
        assert "median 23.8 tok/s" in output
        assert "median 29.6 tok/s" in output
        document = json.loads((directory / "receipt.json").read_text())
        markdown = (directory / "receipt.md").read_text(encoding="utf-8")

        assert document["schema"] == "routereceipt/v1"
        assert document["verdict"] == "LOST"
        assert len(document["cells"]) == 48
        assert set(document["manifest"]) == {"full", "skipped"}
        assert document["speed"] == {
            "tps_full": 23.8,
            "tps_skipped": 29.6,
            "delta_pct": 24.37,
        }
        assert document["fidelity"]["delta_pp"] == -25.0
        assert document["fidelity"]["ci95"][1] < 0
        assert document["fidelity"]["resolution_pp"] == 4.17
        assert document["kld"]["mean"] == 0.0412
        assert document["kld"]["sigma"] == 0.0019
        assert "ci95" not in document["kld"]
        assert (directory / "cells.jsonl").is_file()
        assert (directory / "kld.log").is_file()

        # The card carries both manifests, the 24-row table and the 1-SE KLD.
        assert "6 -> 4 of 384" in markdown
        assert "Mean KLD 0.041200 ± 0.001900 (1 SE" in markdown
        assert "resolution 4.2 pp/item" in markdown
        assert "**LOST**" in markdown
        assert len(re.findall(r"^\| m\d{2} \|", markdown, re.MULTILINE)) == 24

    def test_held_fixture_holds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, _, directory = run_audit(tmp_path, monkeypatch, mode="held")

        assert code == 0
        document = json.loads((directory / "receipt.json").read_text())
        assert document["verdict"] == "HELD"
        assert document["fidelity"]["delta_pp"] == 0.0
        assert document["fidelity"]["ci95"] == [0.0, 0.0]

    def test_twelve_item_fixture_is_undecided(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, _, directory = run_audit(
            tmp_path, monkeypatch, mode="lost", count=12
        )

        assert code == 0
        document = json.loads((directory / "receipt.json").read_text())
        assert document["verdict"] == "UNDECIDED"
        assert document["fidelity"]["items"] == 12
        assert "at least 16" in document["reasons"][0]

    def test_vocabulary_mismatch_records_kld_unavailable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, output, directory = run_audit(
            tmp_path, monkeypatch, mode="held", reap_vocab=1000
        )

        assert code == 0
        document = json.loads((directory / "receipt.json").read_text())
        markdown = (directory / "receipt.md").read_text(encoding="utf-8")
        assert document["kld"] is None
        assert "vocabulary size differs" in document["kld_reason"]
        assert "unavailable" in output
        assert "KLD unavailable" in markdown
        assert "Mean KLD" not in markdown

    def test_a_claim_without_kld_text_says_why(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        claim_path, suite = audit_claim_file(tmp_path, kld=False)
        fake_env(monkeypatch, suite, "held")

        code, _ = invoke(
            "audit", "--claim", str(claim_path), "--out", str(tmp_path / "out")
        )

        assert code == 0
        document = json.loads(
            (tmp_path / "out" / "test-claim" / "receipt.json").read_text()
        )
        assert document["kld"] is None
        assert "kld_text" in document["kld_reason"]

    def test_missing_suite_is_an_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = write_gguf(tmp_path / "models" / "full.gguf")
        data = claim(
            profile(model),
            {"overrides": {"qwen3next.expert_used_count": 4}},
            suite=str(tmp_path / "absent.jsonl"),
        )
        path = write_claim_file(tmp_path / "claim.yaml", data)

        code, output = invoke("audit", "--claim", str(path), "--out", str(tmp_path / "out"))

        assert code == 2
        assert "missing suite" in output

    def test_engine_launch_failure_exits_2_without_traceback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        claim_path, suite = audit_claim_file(tmp_path)
        fake_env(monkeypatch, suite, "held")
        monkeypatch.setenv("ROUTERECEIPT_FAKE_EXIT", "3")

        code, output = invoke(
            "audit", "--claim", str(claim_path), "--out", str(tmp_path / "out")
        )

        assert code == 2
        assert "fixture forced exit 3" in output
        assert "Traceback" not in output


# ---------------------------------------------------------------------------
# m3: integrity, replay and byte-stable re-rendering
# ---------------------------------------------------------------------------


class TestVerify:
    def test_untouched_receipt_is_integrity_ok(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, _, directory = run_audit(tmp_path, monkeypatch, mode="lost")
        assert code == 0

        code, output = invoke("verify", str(directory / "receipt.json"))

        assert code == 0
        assert "INTEGRITY OK" in output
        assert "verdict LOST" in output

    def test_rerendering_from_json_is_byte_identical(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, _, directory = run_audit(tmp_path, monkeypatch, mode="lost")
        assert code == 0

        document = load_document(directory / "receipt.json")

        assert render_markdown(document) == (directory / "receipt.md").read_text(
            encoding="utf-8"
        )
        assert verify_integrity(
            document, markdown_path=directory / "receipt.md"
        ) == []

    def test_a_flipped_cell_is_drift(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, _, directory = run_audit(tmp_path, monkeypatch, mode="lost")
        assert code == 0
        path = directory / "receipt.json"
        document = json.loads(path.read_text())
        for cell in document["cells"]:
            if cell["profile_id"] == "skipped":
                cell["correct"] = not cell["correct"]
                break
        path.write_text(
            json.dumps(document, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        code, output = invoke("verify", str(path))

        assert code == 1
        assert "DRIFT" in output
        assert "cell skipped/m01" in output

    def test_a_missing_cell_makes_the_verdict_undecided(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, _, directory = run_audit(tmp_path, monkeypatch, mode="held")
        assert code == 0
        document = load_document(directory / "receipt.json")
        document["cells"] = [
            cell
            for index, cell in enumerate(document["cells"])
            if not (cell["profile_id"] == "skipped" and index > 40)
        ]

        problems = verify_integrity(document)

        assert any("verdict is 'HELD', recomputed 'UNDECIDED'" in p for p in problems)

    def test_kld_ci95_is_rejected_in_favour_of_sigma(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, _, directory = run_audit(tmp_path, monkeypatch, mode="held")
        assert code == 0
        document = load_document(directory / "receipt.json")
        document["kld"]["ci95"] = [0.0, 0.1]

        problems = verify_integrity(document)

        assert any("sigma" in problem for problem in problems)

    def test_replay_matches_on_the_same_engine(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, _, directory = run_audit(tmp_path, monkeypatch, mode="lost")
        assert code == 0

        code, output = invoke(
            "verify", str(directory / "receipt.json"), "--replay"
        )

        assert code == 0
        assert "REPLAY MATCH" in output
        assert "24/24 cells reproduced" in output

    def test_replay_drifts_after_a_model_change(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, _, directory = run_audit(tmp_path, monkeypatch, mode="lost")
        assert code == 0

        model = tmp_path / "models" / "full.gguf"
        with model.open("ab") as handle:
            handle.write(b"\x00")

        code, output = invoke(
            "verify", str(directory / "receipt.json"), "--replay"
        )

        assert code == 1
        assert "REPLAY DRIFT" in output
        assert "model fingerprint changed for full" in output

    def test_fabricated_speed_block_is_drift(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, _, directory = run_audit(tmp_path, monkeypatch, mode="lost")
        assert code == 0
        document = load_document(directory / "receipt.json")
        document["speed"]["tps_full"] = 99.9

        problems = verify_integrity(document)

        assert any("speed.tps_full" in problem for problem in problems)
        assert any("recomputed 23.8" in problem for problem in problems)

    def test_replay_engine_failure_exits_2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, _, directory = run_audit(tmp_path, monkeypatch, mode="held")
        assert code == 0
        monkeypatch.setenv("ROUTERECEIPT_FAKE_EXIT", "3")

        code, output = invoke(
            "verify", str(directory / "receipt.json"), "--replay"
        )

        assert code == 2
        assert "fixture forced exit 3" in output
        assert "Traceback" not in output


class TestPerProfileBinaries:
    def test_skipped_binary_changes_only_the_skipped_manifest(
        self, tmp_path: Path
    ) -> None:
        model = write_gguf(tmp_path / "models" / "full.gguf")
        alternate = tmp_path / "bin" / "llama-server-alt"
        alternate.parent.mkdir()
        alternate.write_text(
            "#!/bin/sh\necho 'version: 4242 (abc1234)'\n", encoding="utf-8"
        )
        alternate.chmod(0o755)
        full = profile(model, engine=FAKE_ENGINE)
        skipped = {
            "overrides": {"qwen3next.expert_used_count": 4},
            "engine_bin": str(alternate),
        }

        plan = resolve_plan(parse(claim(full, skipped)))

        assert plan.full.engine_bin == str(FAKE_ENGINE)
        assert plan.full.engine_build == "deadbee"
        assert plan.full.argv[0] == str(FAKE_ENGINE)
        assert plan.skipped.engine_bin == str(alternate)
        assert plan.skipped.engine_build == "abc1234"
        assert plan.skipped.argv[0] == str(alternate)
