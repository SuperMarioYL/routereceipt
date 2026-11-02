"""Unit tests for the m1 pair and manifest work.

Everything here runs without a GPU, a checkpoint, or llama.cpp: GGUF fixtures
are metadata-only headers written by the ``gguf`` writer, and the engine is
``tests/fake_llamacpp.py``.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import gguf
import httpx
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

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
from routereceipt.receipt import plan_document, render_plan

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_ENGINE = Path(__file__).resolve().parent / "fake_llamacpp.py"
EXAMPLE_CLAIM = REPO_ROOT / "examples" / "flash-next-22tps.yaml"


def write_gguf(
    path: Path,
    *,
    arch: str = "qwen3next",
    experts: int | None = 6,
    total: int | None = 384,
    array_used: bool = False,
    name: str = "fixture",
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
    writer.add_vocab_size(151936)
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
