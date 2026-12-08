"""Claim schema, GGUF metadata and the two routing profiles.

A claim names one published tok/s number and the two profiles measured against
it. The skipped profile changes routing in one of exactly two ways: an
``<arch>.expert_used_count`` override below the GGUF original, or a different
GGUF (a REAP-pruned artifact) with no override at all. Both kinds share this
code path.

Two llama.cpp facts drive the validation here:

* ``--override-kv`` is silently ignored when the key is array-valued, so the
  scalar assertion is not defensive noise -- without it the "skipped" profile
  would quietly be the full profile.
* the architecture comes from ``general.architecture`` inside the GGUF, never
  from a config field or a filename.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from gguf import GGUFReader, GGUFValueType
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .engine import free_port, probe_build

HEAD_TAIL_BYTES = 8 * 1024 * 1024
FINGERPRINT_METHOD = (
    "sha256(size + head 8MiB + tail 8MiB) per shard; "
    "combined digest over size:digest lines"
)
OVERRIDE_SUFFIX = ".expert_used_count"
SAMPLING = {"temperature": 0.0, "seed": 0, "max_tokens": 512}


class ClaimError(ValueError):
    """The claim file does not match the schema."""


class PlanError(ValueError):
    """The claim parses, but its profiles cannot be resolved safely."""


class ProfileSpec(BaseModel):
    """One profile as written in the claim; ``skipped`` inherits what it omits."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    model: str | None = None
    shards: list[str] | None = None
    overrides: dict[str, int] = Field(default_factory=dict)
    engine_bin: str | None = None
    perplexity_bin: str | None = None
    engine_args: list[str] | None = None


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    source_url: str = Field(pattern=r"^https?://")
    claimed_tps: float | None = Field(default=None, gt=0)
    claimed_settings: dict[str, Any] = Field(default_factory=dict)
    full: ProfileSpec
    skipped: ProfileSpec
    suite: str | None = None
    kld_text: str | None = None

    @field_validator("claimed_settings", mode="before")
    @classmethod
    def _settings_mapping(cls, value: Any) -> Any:
        return {} if value is None else value


class ShardIdentity(BaseModel):
    path: str
    size: int
    sha256: str


class ModelIdentity(BaseModel):
    method: str
    digest: str
    shards: list[ShardIdentity]


class Manifest(BaseModel):
    """The provenance block a receipt prints for one profile."""

    profile_id: str
    kind: Literal["full", "skipped"]
    model: str
    arch: str
    expert_used_count: int | None
    expert_count: int | None
    overrides: dict[str, int]
    engine_bin: str
    engine_build: str
    perplexity_bin: str
    perplexity_build: str
    engine_args: list[str]
    argv: list[str]
    sampling: dict[str, Any]
    identity: ModelIdentity
    suite: str | None = None
    kld_text: str | None = None


class Plan(BaseModel):
    claim_id: str
    source_url: str
    claimed_tps: float | None
    claimed_settings: dict[str, Any]
    full: Manifest
    skipped: Manifest

    @property
    def manifests(self) -> dict[str, Manifest]:
        return {
            manifest.profile_id: manifest for manifest in (self.full, self.skipped)
        }


@dataclass(frozen=True)
class GGUFMeta:
    arch: str
    expert_used_count: int | None
    expert_count: int | None
    used_count_is_array: bool
    vocab_size: int | None = None
    tokenizer_sha256: str | None = None


def load_claim(path: str | os.PathLike[str]) -> Claim:
    claim_path = Path(path)
    try:
        raw = yaml.safe_load(claim_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ClaimError(f"cannot read claim {claim_path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ClaimError(f"claim {claim_path} is not UTF-8: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ClaimError(f"invalid YAML in {claim_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ClaimError(f"claim {claim_path} must be a YAML mapping")
    try:
        return Claim.model_validate(raw)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or '<root>'}: {error['msg']}"
            for error in exc.errors()
        )
        raise ClaimError(f"invalid claim {claim_path}: {details}") from exc


def read_gguf_meta(path: Path, display: str | None = None) -> GGUFMeta:
    """Read architecture, routing width and vocabulary identity from a GGUF.

    The vocabulary is read here because llama-perplexity only logs
    ``inconsistent vocabulary`` and keeps going; RouteReceipt has to compare
    the pair itself before it trusts a KLD number.
    """
    label = display or str(path)
    try:
        reader = GGUFReader(path)
    except Exception as exc:  # gguf raises ValueError/IndexError on damaged files
        raise PlanError(f"{label}: not a readable GGUF file ({exc})") from exc

    arch_field = reader.get_field("general.architecture")
    if (
        arch_field is None
        or not arch_field.types
        or arch_field.types[0] != GGUFValueType.STRING
    ):
        raise PlanError(f"{label}: missing general.architecture")
    arch = arch_field.contents()
    if not isinstance(arch, str) or not arch:
        raise PlanError(f"{label}: general.architecture is not a usable string")

    used_field = reader.get_field(f"{arch}.expert_used_count")
    is_array = bool(
        used_field is not None
        and used_field.types
        and used_field.types[0] == GGUFValueType.ARRAY
    )
    used = None if used_field is None or is_array else _metadata_int(used_field.contents())
    total = None
    total_field = reader.get_field(f"{arch}.expert_count")
    if (
        total_field is not None
        and total_field.types
        and total_field.types[0] != GGUFValueType.ARRAY
    ):
        total = _metadata_int(total_field.contents())

    tokens = _token_list(reader)
    vocab_size = None
    vocab_field = reader.get_field(f"{arch}.vocab_size")
    if (
        vocab_field is not None
        and vocab_field.types
        and vocab_field.types[0] != GGUFValueType.ARRAY
    ):
        vocab_size = _metadata_int(vocab_field.contents())
    if vocab_size is None and tokens is not None:
        vocab_size = len(tokens)

    return GGUFMeta(
        arch=arch,
        expert_used_count=used,
        expert_count=total,
        used_count_is_array=is_array,
        vocab_size=vocab_size,
        tokenizer_sha256=_hash_tokens(tokens),
    )


def _token_list(reader: GGUFReader) -> list[object] | None:
    field = reader.get_field("tokenizer.ggml.tokens")
    if field is None or not field.types or field.types[0] != GGUFValueType.ARRAY:
        return None
    try:
        return list(field.contents())
    except Exception:  # a lazy or truncated array is simply unavailable
        return None


def _hash_tokens(tokens: list[object] | None) -> str | None:
    """Hash the token strings, not the file, so two tokenizers compare directly."""
    if not tokens:
        return None
    digest = hashlib.sha256()
    for token in tokens:
        if isinstance(token, bytes):
            digest.update(token)
        else:
            digest.update(str(token).encode("utf-8", "surrogatepass"))
        digest.update(b"\n")
    return digest.hexdigest()


def fingerprint_shards(shards: Sequence[tuple[str, Path]]) -> ModelIdentity:
    """Fingerprint each shard by size plus its head and tail, then combine.

    Full-file hashing of a 40 GB checkpoint takes minutes; head and tail are
    enough to tell two builds apart, and the method is written into the
    receipt so a reader knows what was hashed.
    """
    identities: list[ShardIdentity] = []
    for display, path in shards:
        size = path.stat().st_size
        digest = hashlib.sha256()
        digest.update(f"{size}\n".encode())
        with path.open("rb") as handle:
            digest.update(handle.read(HEAD_TAIL_BYTES))
            if size > HEAD_TAIL_BYTES:
                handle.seek(max(HEAD_TAIL_BYTES, size - HEAD_TAIL_BYTES))
                digest.update(handle.read(HEAD_TAIL_BYTES))
        identities.append(ShardIdentity(path=display, size=size, sha256=digest.hexdigest()))

    combined = hashlib.sha256()
    for identity in identities:
        combined.update(f"{identity.size}:{identity.sha256}\n".encode())
    return ModelIdentity(
        method=FINGERPRINT_METHOD,
        digest=combined.hexdigest(),
        shards=identities,
    )


def resolve_plan(claim: Claim) -> Plan:
    """Turn a claim into two validated manifests, or raise ``PlanError``."""
    full_spec = claim.full
    if full_spec.model is None:
        raise PlanError(
            "full profile requires model: the GGUF (or first shard) whose "
            "routing is the baseline"
        )
    full_model = full_spec.model
    full_shards = _shard_names(full_spec, full_model, "full")
    _require_files(full_shards)
    full_meta = read_gguf_meta(_fs_path(full_model), full_model)
    _require_scalar_routing(full_meta, full_model)

    skipped_spec = claim.skipped
    skipped_model = skipped_spec.model or full_model
    same_model = _fs_path(skipped_model).resolve() == _fs_path(full_model).resolve()
    if skipped_spec.model is None and skipped_spec.shards is not None:
        raise PlanError(
            "skipped.shards requires skipped.model; omit shards to reuse the full model"
        )
    skipped_shards = (
        full_shards
        if skipped_spec.model is None
        else _shard_names(skipped_spec, skipped_model, "skipped")
    )
    _require_files(skipped_shards)
    skipped_meta = full_meta if same_model else read_gguf_meta(
        _fs_path(skipped_model), skipped_model
    )
    if skipped_meta.arch != full_meta.arch:
        raise PlanError(
            f"skipped profile architecture '{skipped_meta.arch}' does not match "
            f"the full profile '{full_meta.arch}' ({skipped_model})"
        )

    overrides = _validated_overrides(
        skipped_spec.overrides,
        arch=full_meta.arch,
        original=skipped_meta.expert_used_count,
        same_model=same_model,
        model_label=skipped_model,
    )

    if full_spec.engine_bin is None:
        raise PlanError("full profile requires engine_bin (llama-server)")
    if full_spec.perplexity_bin is None:
        raise PlanError("full profile requires perplexity_bin (llama-perplexity)")
    engine_path = _require_executable(full_spec.engine_bin, "engine binary")
    perplexity_path = _require_executable(full_spec.perplexity_bin, "perplexity binary")

    # A profile may name its own binaries; when it omits them it inherits the
    # full profile's. Resolving per profile keeps the manifest that is printed
    # and the receipt's provenance honest about what actually ran.
    if skipped_spec.engine_bin is None:
        skipped_engine_bin = full_spec.engine_bin
        skipped_engine_path = engine_path
    else:
        skipped_engine_bin = skipped_spec.engine_bin
        skipped_engine_path = _require_executable(skipped_engine_bin, "engine binary")
    if skipped_spec.perplexity_bin is None:
        skipped_perplexity_bin = full_spec.perplexity_bin
        skipped_perplexity_path = perplexity_path
    else:
        skipped_perplexity_bin = skipped_spec.perplexity_bin
        skipped_perplexity_path = _require_executable(
            skipped_perplexity_bin, "perplexity binary"
        )
    engine_build = probe_build(engine_path)
    perplexity_build = probe_build(perplexity_path)
    skipped_engine_build = (
        engine_build
        if skipped_engine_path == engine_path
        else probe_build(skipped_engine_path)
    )
    skipped_perplexity_build = (
        perplexity_build
        if skipped_perplexity_path == perplexity_path
        else probe_build(skipped_perplexity_path)
    )

    full_manifest = Manifest(
        profile_id=full_spec.id or "full",
        kind="full",
        model=full_model,
        arch=full_meta.arch,
        expert_used_count=full_meta.expert_used_count,
        expert_count=full_meta.expert_count,
        overrides={},
        engine_bin=full_spec.engine_bin,
        engine_build=engine_build,
        perplexity_bin=full_spec.perplexity_bin,
        perplexity_build=perplexity_build,
        engine_args=list(full_spec.engine_args or []),
        argv=_build_argv(
            engine_bin=full_spec.engine_bin,
            model=full_model,
            engine_args=list(full_spec.engine_args or []),
            overrides={},
        ),
        sampling=dict(SAMPLING),
        identity=fingerprint_shards([(name, _fs_path(name)) for name in full_shards]),
        suite=claim.suite,
        kld_text=claim.kld_text,
    )
    skipped_args = (
        full_spec.engine_args
        if skipped_spec.engine_args is None
        else skipped_spec.engine_args
    )
    skipped_manifest = Manifest(
        profile_id=skipped_spec.id or "skipped",
        kind="skipped",
        model=skipped_model,
        arch=skipped_meta.arch,
        expert_used_count=skipped_meta.expert_used_count,
        expert_count=skipped_meta.expert_count,
        overrides=overrides,
        engine_bin=skipped_engine_bin,
        engine_build=skipped_engine_build,
        perplexity_bin=skipped_perplexity_bin,
        perplexity_build=skipped_perplexity_build,
        engine_args=list(skipped_args or []),
        argv=_build_argv(
            engine_bin=skipped_engine_bin,
            model=skipped_model,
            engine_args=list(skipped_args or []),
            overrides=overrides,
        ),
        sampling=dict(SAMPLING),
        identity=(
            full_manifest.identity
            if same_model
            else fingerprint_shards(
                [(name, _fs_path(name)) for name in skipped_shards]
            )
        ),
        suite=claim.suite,
        kld_text=claim.kld_text,
    )
    if full_manifest.profile_id == skipped_manifest.profile_id:
        raise PlanError(
            f"both profiles are named '{full_manifest.profile_id}'; give them distinct ids"
        )
    return Plan(
        claim_id=claim.id,
        source_url=claim.source_url,
        claimed_tps=claim.claimed_tps,
        claimed_settings=claim.claimed_settings,
        full=full_manifest,
        skipped=skipped_manifest,
    )


def _metadata_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _shard_names(spec: ProfileSpec, model: str, kind: str) -> list[str]:
    if spec.shards is None:
        return [model]
    names = list(spec.shards)
    if not names:
        raise PlanError(f"{kind} profile lists no shards")
    if model not in names:
        raise PlanError(
            f"{kind}.model {model} is not listed in {kind}.shards; "
            "model selects the GGUF that carries the metadata"
        )
    return names


def _require_files(names: Sequence[str]) -> None:
    for name in names:
        path = _fs_path(name)
        if not path.is_file():
            raise PlanError(f"missing shard: {name}")


def _require_scalar_routing(meta: GGUFMeta, label: str) -> None:
    if meta.used_count_is_array:
        raise PlanError(
            f"{label}: {meta.arch}.expert_used_count is array-valued, not a scalar; "
            "llama.cpp ignores --override-kv for array values"
        )
    if meta.expert_used_count is None:
        raise PlanError(
            f"{label}: missing {meta.arch}.expert_used_count; a sparse-MoE GGUF "
            "must declare its active expert count"
        )


def _validated_overrides(
    overrides: dict[str, int],
    *,
    arch: str,
    original: int | None,
    same_model: bool,
    model_label: str,
) -> dict[str, int]:
    key = f"{arch}{OVERRIDE_SUFFIX}"
    if not overrides:
        if same_model:
            raise PlanError(
                f"skipped profile is missing the '{key}' override: with the "
                "same model it would be identical to full routing; point "
                "skipped.model at a REAP-pruned GGUF to skip routing"
            )
        return {}

    for name in overrides:
        if name == key:
            continue
        if name.endswith(OVERRIDE_SUFFIX):
            raise PlanError(
                f"override key '{name}' does not match the model architecture "
                f"'{arch}'; use '{key}'"
            )
        raise PlanError(
            f"unsupported override key '{name}': only '{key}' may be overridden"
        )
    value = overrides[key]
    if value <= 0:
        raise PlanError(f"override {key}=int:{value} must be a positive integer")
    if original is None:
        raise PlanError(
            f"{model_label}: missing {key}; cannot prove the override lowers routing"
        )
    if value >= original:
        raise PlanError(
            f"override {key}=int:{value} is not strictly below the GGUF original "
            f"{key}={original}; refusing to audit a no-op or widened profile"
        )
    return {key: value}


def _build_argv(
    *,
    engine_bin: str,
    model: str,
    engine_args: list[str],
    overrides: dict[str, int],
) -> list[str]:
    argv = [
        engine_bin,
        "-m",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(free_port()),
        "--no-webui",
        "-np",
        "1",
    ]
    argv.extend(engine_args)
    for name, value in overrides.items():
        argv.extend(["--override-kv", f"{name}=int:{value}"])
    return argv


def _fs_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else Path.cwd() / path


def _require_executable(raw: str, label: str) -> Path:
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute() and candidate.parent == Path("."):
        found = shutil.which(raw)
        candidate = Path(found) if found else _fs_path(raw)
    elif not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    if not candidate.is_file():
        raise PlanError(f"missing {label}: {raw}")
    if not os.access(candidate, os.X_OK):
        raise PlanError(f"{label} is not executable: {raw}")
    return candidate
