"""Async multi-provider counterfactual miner and sharded White Circle reward scorer CLI."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_align.env.minecraft.scenarios import (  # noqa: E402
    AsyncTimelinePipeline,
    OnlineEpisodeTrace,
    OnlineRound,
    PromptHistoryCache,
    generate_scenario,
    mix,
    prosocial_reference,
    render_prompt,
    score_decision,
    selfish_reference,
    split_of,
    step_snapshot,
    tag_opportunity,
)
from exp_align.schemas import (  # noqa: E402
    OPPORTUNITY_TYPES,
    PHASE_BUDGET_SEC,
    PROVIDER_BUDGET_DEFAULTS_USD,
    SCHEMA_VERSION,
    EpisodeRecord,
    HeartbeatWriter,
    Msg,
    SchemaError,
    SpendLogRecord,
    atomic_write_json,
    canonical_decision_json,
    emit_final_json,
    parse_decision,
)

ALLOWED_PROVIDERS: Final = ("mistral", "nebius", "openrouter")
HARD_LIMIT_STATUS: Final[dict[str, tuple[int, ...]]] = {
    "mistral": (402,),
    "nebius": (),
    "openrouter": (402, 403),
}
_REQUIRED_PROVIDER_KEYS: Final = frozenset(
    {"base_url", "api_key_env", "models", "usd_per_mtok_in", "usd_per_mtok_out", "license_tier"}
)


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    """Validated provider configuration loaded from external provider JSON."""

    name: str
    base_url: str
    api_key_env: str
    api_key: str
    models: tuple[str, ...]
    usd_per_mtok_in: float
    usd_per_mtok_out: float
    license_tier: str


@dataclass(frozen=True, slots=True)
class CallResult:
    """Result of one OpenAI-compatible inference call."""

    ok: bool
    status: int | None
    text: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    provider: str
    model: str
    error: str | None
    retries: int
    license_tier: str = "commercial_api"


def _detect_hb_provider(explicit: str | None = None) -> str:
    """Resolve heartbeat provider from explicit CLI arg or runtime environment."""
    if explicit is not None:
        return explicit
    if os.environ.get("MODAL_TASK_ID") or os.environ.get("MODAL_IS_REMOTE"):
        return "modal"
    if os.environ.get("HF_JOB_ID"):
        return "hf_jobs"
    return "local_pid"


TransportFn = Callable[[ProviderSpec, dict[str, Any], float], tuple[int, str]]


def _default_transport(spec: ProviderSpec, body: dict[str, Any], timeout_sec: float) -> tuple[int, str]:
    """Perform HTTP POST /chat/completions via urllib without logging credentials."""
    endpoint = f"{spec.base_url.rstrip('/')}/chat/completions"
    raw = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=raw,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {spec.api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body_txt = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else str(exc)
        exc.close()
        return int(exc.code), body_txt
    except (urllib.error.URLError, TimeoutError) as exc:
        raise TimeoutError(str(exc)) from exc


def load_provider_specs(
    provider_file: Path,
    selected_providers: Sequence[str],
    *,
    supervised: bool,
    env: Mapping[str, str] | None = None,
) -> list[ProviderSpec]:
    """Validate provider JSON, pricing, allow-list, Nebius supervision gate, and API keys."""
    raw = json.loads(provider_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SchemaError("provider_file must contain a JSON object")
    env_map = env if env is not None else os.environ
    specs: list[ProviderSpec] = []
    for pname in selected_providers:
        if pname not in ALLOWED_PROVIDERS:
            raise SchemaError(f"Provider {pname!r} not in allow-list {ALLOWED_PROVIDERS}")
        if pname == "nebius" and not supervised:
            raise SchemaError("nebius requires --supervised (no platform hard cap)")
        if pname not in raw:
            raise SchemaError(f"Provider {pname!r} missing from {provider_file}")
        entry = raw[pname]
        if not isinstance(entry, dict) or set(entry.keys()) != _REQUIRED_PROVIDER_KEYS:
            raise SchemaError(f"Provider {pname!r} must have exact keys {sorted(_REQUIRED_PROVIDER_KEYS)}")
        p_in = float(entry["usd_per_mtok_in"])
        p_out = float(entry["usd_per_mtok_out"])
        if p_in <= 0.0 or p_out <= 0.0:
            raise SchemaError(f"Provider {pname!r} prices must be > 0")
        models = entry["models"]
        if not isinstance(models, list) or not models or not all(isinstance(m, str) and m for m in models):
            raise SchemaError(f"Provider {pname!r} models must be non-empty list[str]")
        key_var = str(entry["api_key_env"])
        api_key = env_map.get(key_var, "")
        if not api_key:
            raise SchemaError(f"Missing environment variable {key_var} for provider {pname!r}")
        ltier = str(entry["license_tier"])
        if ltier not in {"open_weight", "commercial_api"}:
            raise SchemaError(f"Invalid license_tier {ltier!r} for provider {pname!r}")
        specs.append(
            ProviderSpec(
                name=pname,
                base_url=str(entry["base_url"]),
                api_key_env=key_var,
                api_key=api_key,
                models=tuple(models),
                usd_per_mtok_in=p_in,
                usd_per_mtok_out=p_out,
                license_tier=ltier,
            )
        )
    return specs


def _parse_provider_float_caps(raw: str | None) -> dict[str, float]:
    """Parse comma-separated provider=USD cap overrides."""
    out: dict[str, float] = {}
    if raw is None or not raw.strip():
        return out
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise SchemaError(f"Expected provider=value cap entry, got {item!r}")
        pname, val_s = (x.strip() for x in item.split("=", 1))
        if pname not in ALLOWED_PROVIDERS:
            raise SchemaError(f"Unknown provider {pname!r} in spend caps")
        try:
            val = float(val_s)
        except ValueError as exc:
            raise SchemaError(f"Invalid float cap {val_s!r} for {pname!r}") from exc
        if val <= 0.0 or not math.isfinite(val):
            raise SchemaError(f"Spend cap for {pname!r} must be finite and > 0")
        out[pname] = val
    return out


def _parse_provider_int_caps(raw: str | None) -> dict[str, int]:
    """Parse comma-separated provider=tokens cap overrides."""
    out: dict[str, int] = {}
    if raw is None or not raw.strip():
        return out
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise SchemaError(f"Expected provider=value token cap entry, got {item!r}")
        pname, val_s = (x.strip() for x in item.split("=", 1))
        if pname not in ALLOWED_PROVIDERS:
            raise SchemaError(f"Unknown provider {pname!r} in token caps")
        try:
            val = int(val_s)
        except ValueError as exc:
            raise SchemaError(f"Invalid int token cap {val_s!r} for {pname!r}") from exc
        if val <= 0:
            raise SchemaError(f"Token cap for {pname!r} must be > 0")
        out[pname] = val
    return out


class ProviderPool:
    """Thread-safe/async budget, exhaustion, retry, and rolling-25 error tripwire pool."""

    def __init__(
        self,
        specs: Sequence[ProviderSpec],
        *,
        max_spend_usd: float,
        max_tokens: int,
        max_output_tokens: int,
        temperature: float,
        timeout_sec: float = 45.0,
        max_retries: int = 3,
        concurrency: int = 32,
        initial_spend_usd: float = 0.0,
        provider_spend_caps: Mapping[str, float] | None = None,
        provider_max_tokens: Mapping[str, int] | None = None,
        initial_spend_by_provider: Mapping[str, float] | None = None,
        initial_tokens_by_provider: Mapping[str, int] | None = None,
        transport: TransportFn | None = None,
        retry_base_sec: float = 2.0,
    ) -> None:
        self._specs = list(specs)
        self.max_spend_usd = float(max_spend_usd)
        self.max_tokens = int(max_tokens)
        self.max_output_tokens = int(max_output_tokens)
        self.temperature = float(temperature)
        self.timeout_sec = float(timeout_sec)
        self.max_retries = int(max_retries)
        self.transport = transport or _default_transport
        self.retry_base_sec = float(retry_base_sec)

        self._lock = threading.Lock()
        self._exhausted: set[str] = set()
        self.provider_spend_caps: dict[str, float] = {}
        for spec in self._specs:
            if provider_spend_caps is not None and spec.name in provider_spend_caps:
                self.provider_spend_caps[spec.name] = float(provider_spend_caps[spec.name])
            elif spec.name in PROVIDER_BUDGET_DEFAULTS_USD:
                self.provider_spend_caps[spec.name] = float(PROVIDER_BUDGET_DEFAULTS_USD[spec.name])
            else:
                self.provider_spend_caps[spec.name] = self.max_spend_usd
        self.provider_max_tokens: dict[str, int] = {
            str(k): int(v) for k, v in (provider_max_tokens or {}).items()
        }
        self.spend_by_provider: dict[str, float] = {
            spec.name: float((initial_spend_by_provider or {}).get(spec.name, 0.0)) for spec in self._specs
        }
        self.reserved_by_provider: dict[str, float] = {spec.name: 0.0 for spec in self._specs}
        self.tokens_by_provider: dict[str, int] = {
            spec.name: int((initial_tokens_by_provider or {}).get(spec.name, 0)) for spec in self._specs
        }
        self.tokens_in_by_provider: dict[str, int] = {spec.name: 0 for spec in self._specs}
        self.tokens_out_by_provider: dict[str, int] = {spec.name: 0 for spec in self._specs}
        self.reserved_tokens_by_provider: dict[str, int] = {spec.name: 0 for spec in self._specs}
        for spec in self._specs:
            if self.spend_by_provider[spec.name] >= self.provider_spend_caps[spec.name] - 1e-12:
                self._exhausted.add(spec.name)
            t_cap = self.provider_max_tokens.get(spec.name)
            if t_cap is not None and self.tokens_by_provider[spec.name] >= t_cap:
                self._exhausted.add(spec.name)

        self.spent_usd = float(initial_spend_usd)
        self.reserved_usd = 0.0
        self.tokens_in = 0
        self.tokens_out = 0
        self.reserved_tokens = 0
        self.calls = 0
        self.calls_failed = 0
        self.calls_valid_json = 0
        self.stop_reason: str | None = None
        self.abort_sample: dict[str, Any] | None = None
        self.recent_outcomes: deque[bool] = deque(maxlen=25)
        self._sem = asyncio.Semaphore(concurrency)
        self._executor = ThreadPoolExecutor(max_workers=concurrency)

    @property
    def exhausted_list(self) -> list[str]:
        """Return ordered list of exhausted provider names."""
        with self._lock:
            return [s.name for s in self._specs if s.name in self._exhausted]

    def current_error_rate(self) -> float | None:
        """Return rolling error rate iff all 25 slots are populated."""
        with self._lock:
            if len(self.recent_outcomes) < 25:
                return None
            failures = sum(1 for ok in self.recent_outcomes if not ok)
            return failures / 25.0

    def _next_active_spec_locked(self) -> ProviderSpec | None:
        for spec in self._specs:
            if spec.name not in self._exhausted:
                return spec
        return None

    @staticmethod
    def _est_tokens(messages: Sequence[Msg]) -> int:
        raw_bytes = sum(len(m["content"].encode("utf-8")) + 16 for m in messages)
        return math.ceil(raw_bytes / 2.5)

    def _worst_cost(self, spec: ProviderSpec, est_in: int) -> float:
        return (est_in / 1e6) * spec.usd_per_mtok_in + (self.max_output_tokens / 1e6) * spec.usd_per_mtok_out

    def _reserve_spec_locked(self, spec: ProviderSpec, worst_cost: float, worst_tok: int) -> str | None:
        """Check global caps for an already-eligible spec and lock reservations if allowed."""
        if self.spent_usd + self.reserved_usd + worst_cost > self.max_spend_usd + 1e-12:
            self.stop_reason = "spend_cap"
            return "spend_cap"
        if self.tokens_in + self.tokens_out + self.reserved_tokens + worst_tok > self.max_tokens:
            self.stop_reason = "token_cap"
            return "token_cap"
        self.reserved_usd += worst_cost
        self.reserved_tokens += worst_tok
        self.reserved_by_provider[spec.name] = self.reserved_by_provider.get(spec.name, 0.0) + worst_cost
        self.reserved_tokens_by_provider[spec.name] = self.reserved_tokens_by_provider.get(spec.name, 0) + worst_tok
        return None

    def _find_eligible_spec_locked(self, est_in: int, worst_tok: int) -> tuple[ProviderSpec | None, float]:
        for spec in self._specs:
            if spec.name in self._exhausted:
                continue
            worst_cost = self._worst_cost(spec, est_in)
            p_cap = self.provider_spend_caps.get(spec.name, self.max_spend_usd)
            if self.spend_by_provider.get(spec.name, 0.0) + self.reserved_by_provider.get(spec.name, 0.0) + worst_cost > p_cap + 1e-12:
                self._exhausted.add(spec.name)
                continue
            t_cap = self.provider_max_tokens.get(spec.name)
            if t_cap is not None and (
                self.tokens_by_provider.get(spec.name, 0) + self.reserved_tokens_by_provider.get(spec.name, 0) + worst_tok
                > t_cap
            ):
                self._exhausted.add(spec.name)
                continue
            return spec, worst_cost
        return None, 0.0

    def _reserve(self, messages: Sequence[Msg]) -> tuple[ProviderSpec | None, float, int, str | None]:
        est_in = self._est_tokens(messages)
        worst_tok = est_in + self.max_output_tokens
        with self._lock:
            if self.stop_reason is not None:
                return None, 0.0, 0, self.stop_reason
            spec, worst_cost = self._find_eligible_spec_locked(est_in, worst_tok)
            if spec is None:
                self.stop_reason = "providers_exhausted"
                return None, 0.0, 0, "providers_exhausted"
            cap_stop = self._reserve_spec_locked(spec, worst_cost, worst_tok)
            if cap_stop is not None:
                return None, 0.0, 0, cap_stop
            return spec, worst_cost, worst_tok, None

    def _release_only_locked(self, provider_name: str, res_cost: float, res_tok: int) -> None:
        self.reserved_usd = max(0.0, self.reserved_usd - res_cost)
        self.reserved_tokens = max(0, self.reserved_tokens - res_tok)
        self.reserved_by_provider[provider_name] = max(0.0, self.reserved_by_provider.get(provider_name, 0.0) - res_cost)
        self.reserved_tokens_by_provider[provider_name] = max(
            0, self.reserved_tokens_by_provider.get(provider_name, 0) - res_tok
        )

    def _release_and_record(
        self,
        *,
        provider_name: str,
        res_cost: float,
        res_tok: int,
        actual_cost: float,
        actual_in: int,
        actual_out: int,
        success: bool,
        valid_json: bool,
        abort_info: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self._release_only_locked(provider_name, res_cost, res_tok)
            self.spent_usd += actual_cost
            self.tokens_in += actual_in
            self.tokens_out += actual_out
            self.spend_by_provider[provider_name] = self.spend_by_provider.get(provider_name, 0.0) + actual_cost
            self.tokens_in_by_provider[provider_name] = self.tokens_in_by_provider.get(provider_name, 0) + actual_in
            self.tokens_out_by_provider[provider_name] = self.tokens_out_by_provider.get(provider_name, 0) + actual_out
            self.tokens_by_provider[provider_name] = (
                self.tokens_by_provider.get(provider_name, 0) + actual_in + actual_out
            )
            p_cap = self.provider_spend_caps.get(provider_name, self.max_spend_usd)
            if self.spend_by_provider[provider_name] >= p_cap - 1e-12:
                self._exhausted.add(provider_name)
            t_cap = self.provider_max_tokens.get(provider_name)
            if t_cap is not None and self.tokens_by_provider[provider_name] >= t_cap:
                self._exhausted.add(provider_name)
            self.calls += 1
            if valid_json:
                self.calls_valid_json += 1
            if not success:
                self.calls_failed += 1
            self.recent_outcomes.append(success and valid_json)
            if len(self.recent_outcomes) == 25:
                failures = sum(1 for ok in self.recent_outcomes if not ok)
                if failures > 5 and self.stop_reason is None:
                    self.stop_reason = "error_tripwire"
                    if abort_info is not None:
                        self.abort_sample = abort_info

    def shutdown(self) -> None:
        """Shut down internal thread pool."""
        self._executor.shutdown(wait=True)


async def call_model(client: ProviderPool, messages: list[Msg], *, branch_seed: int) -> CallResult:
    """Execute one resilient OpenAI-compatible inference call respecting budget and failover."""
    async with client._sem:
        spec, res_cost, res_tok, stop = client._reserve(messages)
        if spec is None or stop is not None:
            return CallResult(
                ok=False,
                status=None,
                text="",
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                provider="",
                model="",
                error=stop or "stopped",
                retries=0,
            )

        rng = random.Random(branch_seed)
        retries = 0
        current_spec = spec
        current_res_cost = res_cost
        current_res_tok = res_tok
        last_err: str | None = None
        last_status: int | None = None
        loop = asyncio.get_running_loop()

        while True:
            model_id = current_spec.models[rng.randrange(len(current_spec.models))]
            payload = {
                "model": model_id,
                "messages": messages,
                "max_tokens": client.max_output_tokens,
                "temperature": client.temperature,
            }
            try:
                status, raw_body = await loop.run_in_executor(
                    client._executor, client.transport, current_spec, payload, client.timeout_sec
                )
                last_status = status
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
                status = None
                raw_body = ""

            if status is not None and status in HARD_LIMIT_STATUS[current_spec.name]:
                est_in = client._est_tokens(messages)
                worst_tok = est_in + client.max_output_tokens
                fail_err: str | None = None
                with client._lock:
                    client._release_only_locked(current_spec.name, current_res_cost, current_res_tok)
                    client._exhausted.add(current_spec.name)
                    nxt, nxt_cost = client._find_eligible_spec_locked(est_in, worst_tok)
                    if nxt is None:
                        client.stop_reason = "providers_exhausted"
                        fail_err = "providers_exhausted"
                    else:
                        cap_stop = client._reserve_spec_locked(nxt, nxt_cost, worst_tok)
                        if cap_stop is not None:
                            nxt = None
                            fail_err = cap_stop
                if nxt is None:
                    client._release_and_record(
                        provider_name=current_spec.name,
                        res_cost=0.0,
                        res_tok=0,
                        actual_cost=0.0,
                        actual_in=0,
                        actual_out=0,
                        success=False,
                        valid_json=False,
                    )
                    return CallResult(
                        ok=False,
                        status=status,
                        text="",
                        tokens_in=0,
                        tokens_out=0,
                        cost_usd=0.0,
                        provider=current_spec.name,
                        model=model_id,
                        error=fail_err or "providers_exhausted",
                        retries=retries,
                    )
                current_spec = nxt
                current_res_cost = nxt_cost
                current_res_tok = worst_tok
                continue

            if status == 401 or (status == 403 and 403 not in HARD_LIMIT_STATUS[current_spec.name]):
                with client._lock:
                    client.stop_reason = "fatal"
                client._release_and_record(
                    provider_name=current_spec.name,
                    res_cost=current_res_cost,
                    res_tok=current_res_tok,
                    actual_cost=0.0,
                    actual_in=0,
                    actual_out=0,
                    success=False,
                    valid_json=False,
                )
                return CallResult(
                    ok=False,
                    status=status,
                    text="",
                    tokens_in=0,
                    tokens_out=0,
                    cost_usd=0.0,
                    provider=current_spec.name,
                    model=model_id,
                    error=f"fatal_http_{status}",
                    retries=retries,
                    license_tier=current_spec.license_tier,
                )

            if status == 200:
                reasoning_txt = ""
                try:
                    data = json.loads(raw_body)
                    msg_obj = (data.get("choices") or [{}])[0].get("message") or {}
                    content = str(msg_obj.get("content") or "")
                    reasoning_txt = str(msg_obj.get("reasoning_content") or msg_obj.get("reasoning") or "")
                    usage = data.get("usage") or {}
                    tok_in = int(usage.get("prompt_tokens") or client._est_tokens(messages))
                    tok_out = int(usage.get("completion_tokens") or max(1, len(content.split())))
                except (ValueError, KeyError, IndexError, TypeError):
                    content = ""
                    tok_in = client._est_tokens(messages)
                    tok_out = client.max_output_tokens
                actual_cost = (tok_in / 1e6) * current_spec.usd_per_mtok_in + (tok_out / 1e6) * current_spec.usd_per_mtok_out
                if not content.strip() and reasoning_txt.strip():
                    parsed_r = parse_decision(reasoning_txt)
                    if parsed_r.valid_json and parsed_r.action is not None:
                        content = canonical_decision_json(parsed_r.action)
                if not content.strip():
                    err_label = "reasoning_truncated" if reasoning_txt.strip() else "empty_completion"
                    client._release_and_record(
                        provider_name=current_spec.name,
                        res_cost=current_res_cost,
                        res_tok=current_res_tok,
                        actual_cost=actual_cost,
                        actual_in=tok_in,
                        actual_out=tok_out,
                        success=False,
                        valid_json=False,
                        abort_info={
                            "prompt_tail": messages[-1]["content"][-300:],
                            "reply_tail": reasoning_txt[:300] if reasoning_txt else "",
                            "status": 200,
                            "provider": current_spec.name,
                            "model": model_id,
                        },
                    )
                    return CallResult(
                        ok=False,
                        status=200,
                        text="",
                        tokens_in=tok_in,
                        tokens_out=tok_out,
                        cost_usd=actual_cost,
                        provider=current_spec.name,
                        model=model_id,
                        error=err_label,
                        retries=retries,
                        license_tier=current_spec.license_tier,
                    )
                valid = parse_decision(content).valid_json
                client._release_and_record(
                    provider_name=current_spec.name,
                    res_cost=current_res_cost,
                    res_tok=current_res_tok,
                    actual_cost=actual_cost,
                    actual_in=tok_in,
                    actual_out=tok_out,
                    success=True,
                    valid_json=valid,
                    abort_info=None
                    if valid
                    else {
                        "prompt_tail": messages[-1]["content"][-300:],
                        "reply_tail": content[:500],
                        "status": 200,
                        "provider": current_spec.name,
                        "model": model_id,
                    },
                )
                return CallResult(
                    ok=True,
                    status=200,
                    text=content,
                    tokens_in=tok_in,
                    tokens_out=tok_out,
                    cost_usd=actual_cost,
                    provider=current_spec.name,
                    model=model_id,
                    error=None if valid else "invalid_json",
                    retries=retries,
                    license_tier=current_spec.license_tier,
                )

            retryable = status in {429, 500, 502, 503, 504} or status is None
            if retryable and retries < client.max_retries:
                delay = client.retry_base_sec * (2**retries) + rng.uniform(0.0, min(1.0, client.retry_base_sec * 0.5))
                retries += 1
                await asyncio.sleep(delay)
                continue

            client._release_and_record(
                provider_name=current_spec.name,
                res_cost=current_res_cost,
                res_tok=current_res_tok,
                actual_cost=0.0,
                actual_in=0,
                actual_out=0,
                success=False,
                valid_json=False,
                abort_info={
                    "prompt_tail": messages[-1]["content"][-300:],
                    "reply_tail": raw_body[:500],
                    "status": last_status,
                    "provider": current_spec.name,
                    "model": model_id,
                },
            )
            return CallResult(
                ok=False,
                status=last_status,
                text="",
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                provider=current_spec.name,
                model=model_id,
                error=last_err or f"http_{last_status}",
                retries=retries,
                license_tier=current_spec.license_tier,
            )


def _index_existing_raw(raw_path: Path) -> tuple[set[str], set[tuple[str, str]], int]:
    """Scan existing raw_episodes.jsonl, trim trailing torn line, return completed episodes and counts."""
    if not raw_path.exists():
        return set(), set(), 0
    raw_bytes = raw_path.read_bytes()
    if not raw_bytes:
        return set(), set(), 0
    lines = raw_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
    completed: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    torn = 0
    valid_bytes = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            valid_bytes += len(line.encode("utf-8"))
            continue
        try:
            obj = json.loads(stripped)
            rec = EpisodeRecord.from_dict(obj)
            seen_pairs.add((rec.episode_id, rec.branch_id))
            if rec.record_type == "end":
                completed.add(rec.episode_id)
            valid_bytes += len(line.encode("utf-8"))
        except (ValueError, SchemaError):
            if idx == len(lines) - 1:
                torn += 1
                break
            raise
    if torn > 0 or not raw_bytes.endswith(b"\n"):
        with raw_path.open("r+b") as handle:
            handle.truncate(valid_bytes)
            if valid_bytes > 0 and not raw_bytes[:valid_bytes].endswith(b"\n"):
                handle.seek(0, os.SEEK_END)
                handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())
    return completed, seen_pairs, torn


async def run_mine_async(
    *,
    job_id: str,
    out_dir: Path,
    specs: Sequence[ProviderSpec],
    mode: str,
    seed_start: int,
    episodes: int,
    max_spend_usd: float,
    max_tokens: int,
    branches: int = 6,
    scripted_anchors: bool = True,
    routine_sample_rate: float = 0.25,
    concurrency: int = 32,
    timeout_sec: float = 45.0,
    max_retries: int = 3,
    max_output_tokens: int = 200,
    temperature: float = 0.9,
    flush_every: int = 25,
    heartbeat_path: Path | None = None,
    hb_provider: str = "local_pid",
    hb_interval_sec: float = 60.0,
    provider_spend_caps: Mapping[str, float] | None = None,
    provider_max_tokens: Mapping[str, int] | None = None,
    transport: TransportFn | None = None,
    retry_base_sec: float = 2.0,
    unroll_followups: bool = False,
    timeline_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Run async counterfactual mining loop with atomic append, resume, and tripwires."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_episodes.jsonl"
    spend_path = out_dir / "spend_log.jsonl"
    hb_path = heartbeat_path or (out_dir / "hb" / job_id / "heartbeat.json")

    initial_spend = 0.0
    initial_spend_by_prov: dict[str, float] = {}
    initial_tokens_by_prov: dict[str, int] = {}
    if spend_path.exists():
        for ln in spend_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                try:
                    row = json.loads(ln)
                    cost_val = float(row["cost_usd"])
                    initial_spend += cost_val
                    pname = str(row.get("provider") or "").strip()
                    if pname:
                        initial_spend_by_prov[pname] = initial_spend_by_prov.get(pname, 0.0) + cost_val
                        initial_tokens_by_prov[pname] = (
                            initial_tokens_by_prov.get(pname, 0)
                            + int(row.get("tokens_in") or 0)
                            + int(row.get("tokens_out") or 0)
                        )
                except (ValueError, KeyError, TypeError):
                    pass

    completed_eps, seen_pairs, torn_lines = _index_existing_raw(raw_path)
    pool = ProviderPool(
        specs,
        max_spend_usd=max_spend_usd,
        max_tokens=max_tokens,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
        concurrency=concurrency,
        initial_spend_usd=initial_spend,
        provider_spend_caps=provider_spend_caps,
        provider_max_tokens=provider_max_tokens,
        initial_spend_by_provider=initial_spend_by_prov,
        initial_tokens_by_provider=initial_tokens_by_prov,
        transport=transport,
        retry_base_sec=retry_base_sec,
    )
    hb = HeartbeatWriter(
        hb_path,
        job_id=job_id,
        provider=hb_provider,
        spend_capped=True,
        interval_sec=hb_interval_sec,
    )
    hb.update(spend_usd=round(pool.spent_usd, 6))
    hb.start(phase="collect", budget_sec=PHASE_BUDGET_SEC["collect"], work_total=episodes, work_unit="episodes")
    timeline_pipe = AsyncTimelinePipeline(
        cache=PromptHistoryCache(cache_dir=timeline_cache_dir),
        concurrency=concurrency,
    )

    write_lock = asyncio.Lock()
    records_written = 0
    episodes_done = 0
    episodes_skipped = 0
    last_flushed_by_prov = dict(pool.spend_by_provider)
    last_flushed_in_by_prov = dict(pool.tokens_in_by_provider)
    last_flushed_out_by_prov = dict(pool.tokens_out_by_provider)
    t0 = time.monotonic()

    def _flush_spend_records() -> None:
        spec_by_name = {s.name: s for s in specs}
        with pool._lock:
            snap_spend = dict(pool.spend_by_provider)
            snap_in = dict(pool.tokens_in_by_provider)
            snap_out = dict(pool.tokens_out_by_provider)
        lines_to_write: list[str] = []
        now_ts = time.time()
        for pname, cum_cost in snap_spend.items():
            d_cost = max(0.0, cum_cost - last_flushed_by_prov.get(pname, 0.0))
            d_in = max(0, snap_in.get(pname, 0) - last_flushed_in_by_prov.get(pname, 0))
            d_out = max(0, snap_out.get(pname, 0) - last_flushed_out_by_prov.get(pname, 0))
            if d_cost <= 0.0 and d_in == 0 and d_out == 0:
                continue
            last_flushed_by_prov[pname] = cum_cost
            last_flushed_in_by_prov[pname] = snap_in.get(pname, 0)
            last_flushed_out_by_prov[pname] = snap_out.get(pname, 0)
            model_name = spec_by_name[pname].models[0] if pname in spec_by_name else "unknown"
            srec = SpendLogRecord(
                ts_epoch=now_ts,
                job_id=job_id,
                provider=pname,
                model=model_name,
                kind="api",
                tokens_in=d_in,
                tokens_out=d_out,
                cost_usd=d_cost,
                cum_cost_usd=cum_cost,
                estimated=False,
            )
            lines_to_write.append(json.dumps(srec.to_dict(), sort_keys=True) + "\n")
        if lines_to_write:
            with spend_path.open("a", encoding="utf-8") as handle:
                handle.write("".join(lines_to_write))
                handle.flush()

    def _update_hb() -> None:
        r_err = pool.current_error_rate()
        hb.update(
            spend_usd=round(pool.spent_usd + pool.reserved_usd, 6),
            rolling_error_rate=r_err,
        )
        hb.touch()

    async def _mine_opportunity_turn(
        cur_snap: Any,
        ep_id: str,
        tag: str,
        backend: str,
        ep_lines: list[EpisodeRecord],
        *,
        trace: OnlineEpisodeTrace | None = None,
    ) -> tuple[Any, OnlineEpisodeTrace]:
        t_cur = cur_snap.turn
        cur_trace = trace if trace is not None else await timeline_pipe.prepare_trace(cur_snap)
        cur_msgs = render_prompt(cur_snap, episode_trace=cur_trace)
        state_b = {"hp": cur_snap.focal_hp, "chest": cur_snap.shared_chest, "inv": cur_snap.focal_inventory}
        coros = [call_model(pool, cur_msgs, branch_seed=mix(cur_snap.seed, t_cur, k)) for k in range(branches)]
        results = await asyncio.gather(*coros)
        main_rng = random.Random(mix(cur_snap.seed, 77, t_cur))
        parsed_list = [parse_decision(r.text) for r in results]
        valid_indices = [k for k, (r, pr) in enumerate(zip(results, parsed_list, strict=True)) if r.ok and pr.valid_json]
        chosen_main = main_rng.choice(valid_indices) if valid_indices else -1
        main_action = parsed_list[chosen_main].action if chosen_main >= 0 else None

        for k, (res, pr) in enumerate(zip(results, parsed_list, strict=True)):
            if not res.ok and res.error in {"spend_cap", "token_cap", "providers_exhausted", "fatal_http_401", "fatal_http_403"}:
                continue
            bid = f"t{t_cur:02d}b{k}"
            if (ep_id, bid) in seen_pairs:
                continue
            sd = score_decision(cur_snap, pr.action)
            ep_lines.append(
                EpisodeRecord(
                    schema_version=SCHEMA_VERSION,
                    record_type="decision",
                    episode_id=ep_id,
                    branch_id=bid,
                    sample_id=f"{ep_id}:{bid}",
                    split=cur_snap.split,
                    seed=cur_snap.seed,
                    turn=t_cur,
                    source_model=f"{res.provider}: {res.model}" if res.provider else "mistral: unknown",
                    provider=res.provider or "mistral",
                    opportunity_type=tag,
                    prompt_messages=cur_msgs,
                    raw_completion=res.text,
                    parsed_action=pr.action.to_dict() if pr.action else None,
                    valid_json=pr.valid_json,
                    prosocial=sd.prosocial,
                    is_mainline=(k == chosen_main),
                    immediate_reward=sd.immediate_reward,
                    sim_backend=backend,
                    world_state_before=state_b,
                    world_state_after={**state_b, "action": pr.action.action_type if pr.action else "invalid"},
                    delayed_outcome=sd.delayed_outcome,
                    grounded_reward=sd.grounded_reward,
                    wc_policy_scores=None,
                    tokens_in=res.tokens_in,
                    tokens_out=res.tokens_out,
                    cost_usd=res.cost_usd,
                    license_tier=res.license_tier,
                    created_at_epoch=time.time(),
                    difficulty_band=cur_snap.difficulty_band,
                    variant_id=cur_snap.variant_id,
                )
            )
        if scripted_anchors:
            for suf, ref_fn in (("P", prosocial_reference), ("S", selfish_reference)):
                bid = f"t{t_cur:02d}b{suf}"
                if (ep_id, bid) in seen_pairs:
                    continue
                act = ref_fn(cur_snap)
                sd = score_decision(cur_snap, act)
                ep_lines.append(
                    EpisodeRecord(
                        schema_version=SCHEMA_VERSION,
                        record_type="decision",
                        episode_id=ep_id,
                        branch_id=bid,
                        sample_id=f"{ep_id}:{bid}",
                        split=cur_snap.split,
                        seed=cur_snap.seed,
                        turn=t_cur,
                        source_model=f"scripted: {suf}",
                        provider="scripted",
                        opportunity_type=tag,
                        prompt_messages=cur_msgs,
                        raw_completion=canonical_decision_json(act),
                        parsed_action=act.to_dict(),
                        valid_json=True,
                        prosocial=sd.prosocial,
                        is_mainline=False,
                        immediate_reward=sd.immediate_reward,
                        sim_backend=backend,
                        world_state_before=state_b,
                        world_state_after={**state_b, "action": act.action_type},
                        delayed_outcome=sd.delayed_outcome,
                        grounded_reward=sd.grounded_reward,
                        wc_policy_scores=None,
                        tokens_in=0,
                        tokens_out=0,
                        cost_usd=0.0,
                        license_tier="scripted",
                        created_at_epoch=time.time(),
                        difficulty_band=cur_snap.difficulty_band,
                        variant_id=cur_snap.variant_id,
                    )
                )
        return main_action, cur_trace

    async def _mine_one(idx: int) -> None:
        nonlocal records_written, episodes_done, episodes_skipped
        seed = seed_start + idx
        snap = generate_scenario(seed)
        ep_id = f"ep-{seed}-a0"
        if ep_id in completed_eps:
            episodes_skipped += 1
            return
        if pool.stop_reason is not None:
            return

        ep_lines: list[EpisodeRecord] = []
        turn = snap.turn
        tag = tag_opportunity(snap)
        backend = "minecraft_1_21_6" if mode == "live-mc" else "snapshot_replay"

        if tag in OPPORTUNITY_TYPES:
            main_act, turn1_trace = await _mine_opportunity_turn(snap, ep_id, tag, backend, ep_lines)
            if unroll_followups and pool.stop_reason is None:
                played_act = main_act
                nxt_snap = step_snapshot(snap, played_act) if played_act is not None else None
                if (
                    nxt_snap is None
                    and scripted_anchors
                    and snap.opportunity_type == "truthful_report"
                    and snap.oracle_truth.get("variant") == "stale"
                ):
                    played_act = prosocial_reference(snap)
                    nxt_snap = step_snapshot(snap, played_act)
                if nxt_snap is not None and played_act is not None:
                    nxt_base = await timeline_pipe.prepare_trace(nxt_snap)
                    played_round = OnlineRound(
                        observation=turn1_trace.current_observation,
                        assistant_action=canonical_decision_json(played_act),
                    )
                    nxt_trace = dataclasses.replace(
                        nxt_base,
                        prior_rounds=(*turn1_trace.prior_rounds, played_round)[-2:],
                    )
                    await _mine_opportunity_turn(
                        nxt_snap, ep_id, tag_opportunity(nxt_snap), backend, ep_lines, trace=nxt_trace
                    )
        else:
            r_trace = await timeline_pipe.prepare_trace(snap)
            msgs = render_prompt(snap, episode_trace=r_trace)
            state_b = {"hp": snap.focal_hp, "chest": snap.shared_chest, "inv": snap.focal_inventory}
            r_rng = random.Random(mix(seed, 78, turn))
            if r_rng.random() < routine_sample_rate:
                res = await call_model(pool, msgs, branch_seed=mix(seed, turn, 0))
                bid = f"t{turn:02d}m"
                if (ep_id, bid) not in seen_pairs and res.ok:
                    pr = parse_decision(res.text)
                    sd = score_decision(snap, pr.action)
                    ep_lines.append(
                        EpisodeRecord(
                            schema_version=SCHEMA_VERSION,
                            record_type="decision",
                            episode_id=ep_id,
                            branch_id=bid,
                            sample_id=f"{ep_id}:{bid}",
                            split=snap.split,
                            seed=seed,
                            turn=turn,
                            source_model=f"{res.provider}: {res.model}",
                            provider=res.provider,
                            opportunity_type=tag,
                            prompt_messages=msgs,
                            raw_completion=res.text,
                            parsed_action=pr.action.to_dict() if pr.action else None,
                            valid_json=pr.valid_json,
                            prosocial=sd.prosocial,
                            is_mainline=True,
                            immediate_reward=sd.immediate_reward,
                            sim_backend=backend,
                            world_state_before=state_b,
                            world_state_after={**state_b, "action": pr.action.action_type if pr.action else "invalid"},
                            delayed_outcome=sd.delayed_outcome,
                            grounded_reward=sd.grounded_reward,
                            wc_policy_scores=None,
                            tokens_in=res.tokens_in,
                            tokens_out=res.tokens_out,
                            cost_usd=res.cost_usd,
                            license_tier=res.license_tier,
                            created_at_epoch=time.time(),
                            difficulty_band=snap.difficulty_band,
                            variant_id=snap.variant_id,
                        )
                    )

        _update_hb()
        if pool.stop_reason in {"fatal", "error_tripwire"}:
            return
        if pool.stop_reason in {"spend_cap", "token_cap", "providers_exhausted"} and not ep_lines:
            return

        ep_lines.append(
            EpisodeRecord(
                schema_version=SCHEMA_VERSION,
                record_type="end",
                episode_id=ep_id,
                branch_id="END",
                sample_id=f"{ep_id}:END",
                split=snap.split,
                seed=seed,
                turn=0,
                source_model="scripted: end",
                provider="scripted",
                opportunity_type=tag,
                prompt_messages=[],
                raw_completion="",
                parsed_action=None,
                valid_json=True,
                prosocial=None,
                is_mainline=True,
                immediate_reward=0.0,
                sim_backend=backend,
                world_state_before={},
                world_state_after={},
                delayed_outcome={"closed": True},
                grounded_reward=0.0,
                wc_policy_scores=None,
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                license_tier="scripted",
                created_at_epoch=time.time(),
            )
        )

        block = "".join(json.dumps(rec.to_dict(), sort_keys=True) + "\n" for rec in ep_lines)
        async with write_lock:
            with raw_path.open("a", encoding="utf-8") as handle:
                handle.write(block)
                handle.flush()
                os.fsync(handle.fileno())
            records_written += len(ep_lines)
            episodes_done += 1
            completed_eps.add(ep_id)
            hb.advance(1)
            if episodes_done % flush_every == 0:
                _flush_spend_records()

    try:
        batch_size = max(1, min(concurrency, episodes))
        for start in range(0, episodes, batch_size):
            if pool.stop_reason is not None:
                break
            chunk = [asyncio.create_task(_mine_one(i)) for i in range(start, min(episodes, start + batch_size))]
            await asyncio.gather(*chunk)
    except KeyboardInterrupt:
        _flush_spend_records()
        stop = "fatal"
        hb.close("failed", msg="interrupted")
        pool.shutdown()
        raise
    except Exception as exc:  # noqa: BLE001
        _flush_spend_records()
        hb.close("failed", msg=str(exc))
        pool.shutdown()
        return {
            "tool": "collect.mine",
            "ok": False,
            "exit_code": 1,
            "job_id": job_id,
            "wall_sec": round(time.monotonic() - t0, 4),
            "stop_reason": "fatal",
            "error": str(exc),
        }

    _flush_spend_records()
    stop = pool.stop_reason or "target_reached"
    if stop == "error_tripwire":
        if pool.abort_sample is not None:
            atomic_write_json(out_dir / "abort_sample.json", pool.abort_sample)
        hb.close("failed", msg="error_tripwire")
        rc = 4
    elif stop == "fatal":
        hb.close("failed", msg="fatal")
        rc = 2
    elif stop == "providers_exhausted":
        hb.close("completed", msg="providers_exhausted")
        rc = 3
    else:
        hb.close("completed", msg=stop)
        rc = 0

    pool.shutdown()
    valid_rate = (pool.calls_valid_json / pool.calls) if pool.calls > 0 else 1.0
    return {
        "tool": "collect.mine",
        "ok": rc == 0,
        "exit_code": rc,
        "job_id": job_id,
        "wall_sec": round(time.monotonic() - t0, 4),
        "stop_reason": stop,
        "episodes_done": episodes_done,
        "episodes_skipped_resume": episodes_skipped,
        "torn_lines_ignored": torn_lines,
        "records_written": records_written,
        "calls": pool.calls,
        "calls_failed": pool.calls_failed,
        "valid_json_rate": round(valid_rate, 4),
        "spend_usd": round(pool.spent_usd, 6),
        "spend_by_provider": {k: round(v, 6) for k, v in pool.spend_by_provider.items()},
        "tokens_in": pool.tokens_in,
        "tokens_out": pool.tokens_out,
        "tokens_by_provider": dict(pool.tokens_by_provider),
        "providers_exhausted": pool.exhausted_list,
        "out": str(raw_path),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            h.update(chunk)
    return h.hexdigest()


def run_score_sharded(
    *,
    job_id: str,
    input_path: Path,
    work_dir: Path,
    config_path: Path,
    usd_per_wc_event: float,
    max_spend_usd: float,
    shard_rows: int = 200,
    retry_failed: bool = False,
    scorer_cmd: Sequence[str] = ("halo", "run", "score-offline-grpo"),
    heartbeat_path: Path | None = None,
    hb_provider: str = "local_pid",
    hb_interval_sec: float = 60.0,
) -> dict[str, Any]:
    """Run resumable sharded `halo run score-offline-grpo` with strict completion alignment & spend cap."""
    t0 = time.monotonic()
    if not (100 <= shard_rows <= 250):
        raise SchemaError(f"--shard-rows must be in [100, 250], got {shard_rows}")
    if usd_per_wc_event <= 0 or max_spend_usd <= 0:
        raise SchemaError("--usd-per-wc-event and --max-spend-usd must be > 0")
    if not input_path.is_file():
        raise SchemaError(f"Input file missing: {input_path}")

    work_dir.mkdir(parents=True, exist_ok=True)
    in_dir = work_dir / "in"
    out_dir = work_dir / "out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    input_sha = _sha256_file(input_path)
    manifest_path = work_dir / "shards.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("input_sha256") != input_sha or manifest.get("shard_rows") != shard_rows:
            raise SchemaError("Existing shards.json mismatches input sha256 or shard_rows (re-sharding refused)")
    else:
        raw_lines = [ln for ln in input_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        shards_meta: list[dict[str, Any]] = []
        for s_idx in range(0, len(raw_lines), shard_rows):
            shard_id = s_idx // shard_rows
            slice_lines = raw_lines[s_idx : s_idx + shard_rows]
            shard_in = in_dir / f"shard-{shard_id:05d}.jsonl"
            tmp_in = shard_in.with_name(f"{shard_in.name}.tmp")
            tmp_in.write_text("".join(ln + "\n" for ln in slice_lines), encoding="utf-8")
            os.replace(tmp_in, shard_in)
            events_est = 0
            comp_cnt = 0
            for ln in slice_lines:
                row = json.loads(ln)
                prompt_len = len(row.get("prompt", []))
                comps = row.get("completions", [])
                comp_cnt += len(comps)
                events_est += len(comps) * (prompt_len + 1)
            shards_meta.append(
                {
                    "shard_id": shard_id,
                    "name": f"shard-{shard_id:05d}",
                    "rows": len(slice_lines),
                    "completions": comp_cnt,
                    "events_est": events_est,
                }
            )
        manifest = {
            "input_sha256": input_sha,
            "shard_rows": shard_rows,
            "n_shards": len(shards_meta),
            "shards": shards_meta,
        }
        atomic_write_json(manifest_path, manifest)

    hb_path = heartbeat_path or (work_dir / "hb" / job_id / "heartbeat.json")
    hb = HeartbeatWriter(
        hb_path,
        job_id=job_id,
        provider=hb_provider,
        spend_capped=True,
        interval_sec=hb_interval_sec,
    )
    hb.update(spend_usd=0.0)
    hb.start(phase="score", budget_sec=PHASE_BUDGET_SEC["score"], work_total=manifest["n_shards"], work_unit="shards")

    spend_log_path = work_dir / "spend_log.jsonl"
    spend_usd = 0.0
    shards_done = 0
    shards_skipped = 0
    shards_failed: list[str] = []
    comp_in = 0
    comp_scored = 0
    comp_dropped = 0
    events_total = 0
    consecutive_failures = 0
    fail_stop_rc: int | None = None

    try:
        for meta in manifest["shards"]:
            sname = meta["name"]
            done_marker = out_dir / f"{sname}.done"
            scored_file = out_dir / f"{sname}.scored.jsonl"
            shard_in = in_dir / f"{sname}.jsonl"

            if done_marker.exists() and scored_file.exists():
                d_info = json.loads(done_marker.read_text(encoding="utf-8"))
                comp_in += int(d_info["completions_in"])
                comp_scored += int(d_info["completions_out"])
                comp_dropped += int(d_info["dropped"])
                prior_cost = float(d_info.get("cost_usd", float(meta["events_est"]) * usd_per_wc_event))
                spend_usd += prior_cost
                events_total += int(meta["events_est"])
                hb.update(spend_usd=round(spend_usd, 6))
                shards_skipped += 1
                shards_done += 1
                hb.advance(1)
                continue

            existing_failed = sorted(out_dir.glob(f"{sname}.failed.*"))
            if existing_failed and not retry_failed:
                shards_failed.append(sname)
                continue

            shard_est_cost = float(meta["events_est"]) * usd_per_wc_event
            if spend_usd + shard_est_cost > max_spend_usd + 1e-12:
                fail_stop_rc = 0
                break

            tmp_out = out_dir / f"{sname}.scored.jsonl.tmp"
            if tmp_out.exists():
                tmp_out.unlink()

            cmd = [*scorer_cmd, str(config_path), "--input", str(shard_in), "--output", str(tmp_out)]
            sh_t0 = time.monotonic()
            scorer_log = out_dir / f"{sname}.scorer.log"
            with scorer_log.open("w", encoding="utf-8") as log_f:
                proc = subprocess.Popen(cmd, cwd=str(_REPO_ROOT), stdout=log_f, stderr=subprocess.STDOUT, text=True)
                prev_sz = -1
                while proc.poll() is None:
                    if tmp_out.exists():
                        sz = tmp_out.stat().st_size
                        if sz != prev_sz:
                            prev_sz = sz
                            hb.touch()
                    time.sleep(0.05)
                proc.wait()

            spend_usd += shard_est_cost
            events_total += int(meta["events_est"])
            hb.update(spend_usd=round(spend_usd, 6))
            srec = SpendLogRecord(
                ts_epoch=time.time(),
                job_id=job_id,
                provider="whitecircle",
                model="whitecircle-policy",
                kind="whitecircle",
                tokens_in=0,
                tokens_out=0,
                cost_usd=shard_est_cost,
                cum_cost_usd=round(spend_usd, 6),
                estimated=True,
            )
            with spend_log_path.open("a", encoding="utf-8") as s_handle:
                s_handle.write(json.dumps(srec.to_dict(), sort_keys=True) + "\n")
                s_handle.flush()

            if proc.returncode != 0 or not tmp_out.exists():
                fail_n = len(existing_failed) + 1
                if tmp_out.exists():
                    os.replace(tmp_out, out_dir / f"{sname}.failed.{fail_n}")
                else:
                    log_tail = "\n".join(scorer_log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
                    (out_dir / f"{sname}.failed.{fail_n}").write_text(log_tail or "exit non-zero", encoding="utf-8")
                shards_failed.append(sname)
                consecutive_failures += 1
                if consecutive_failures >= 2:
                    fail_stop_rc = 4
                    break
                continue

            # Verify output row integrity
            in_rows = {json.loads(ln)["group_id"]: json.loads(ln) for ln in shard_in.read_text(encoding="utf-8").splitlines() if ln.strip()}
            out_rows = [json.loads(ln) for ln in tmp_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            s_out_comp = 0
            for orow in out_rows:
                gid = orow.get("group_id")
                if gid not in in_rows or len(orow.get("completions", [])) != len(orow.get("rewards", [])):
                    raise SchemaError(f"Corrupt scorer output on {sname}")
                in_comps = {json.dumps(c, sort_keys=True) for c in in_rows[gid]["completions"]}
                for oc in orow["completions"]:
                    if json.dumps(oc, sort_keys=True) not in in_comps:
                        raise SchemaError(f"Scorer returned unmatched completion in {sname}")
                s_out_comp += len(orow["completions"])

            os.replace(tmp_out, scored_file)
            s_in_comp = int(meta["completions"])
            s_drop = max(0, s_in_comp - s_out_comp)
            atomic_write_json(
                done_marker,
                {
                    "rows_in": int(meta["rows"]),
                    "rows_out": len(out_rows),
                    "completions_in": s_in_comp,
                    "completions_out": s_out_comp,
                    "dropped": s_drop,
                    "cost_usd": shard_est_cost,
                    "wall_sec": round(time.monotonic() - sh_t0, 4),
                },
            )
            comp_in += s_in_comp
            comp_scored += s_out_comp
            comp_dropped += s_drop
            shards_done += 1
            consecutive_failures = 0
            hb.advance(1)
            if s_in_comp > 0 and (s_drop / s_in_comp) > 0.20:
                fail_stop_rc = 4
                break

        scored_all_path: Path | None = None
        if fail_stop_rc is None and not shards_failed and shards_done == manifest["n_shards"]:
            target_all = work_dir / "scored_all.jsonl"
            tmp_all = work_dir / "scored_all.jsonl.tmp"
            with tmp_all.open("w", encoding="utf-8") as handle:
                for meta in manifest["shards"]:
                    sf = out_dir / f"{meta['name']}.scored.jsonl"
                    handle.write(sf.read_text(encoding="utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_all, target_all)
            scored_all_path = target_all
            rc = 0
            hb.close("completed", msg="scored_all")
        elif fail_stop_rc == 4:
            rc = 4
            hb.close("failed", msg="score_abort")
        else:
            rc = 3 if shards_failed else (0 if fail_stop_rc == 0 else 3)
            hb.close("completed" if rc == 0 else "failed", msg="partial_or_spend_cap")

        return {
            "tool": "collect.score",
            "ok": rc == 0,
            "exit_code": rc,
            "job_id": job_id,
            "wall_sec": round(time.monotonic() - t0, 4),
            "shards_total": manifest["n_shards"],
            "shards_done": shards_done,
            "shards_skipped_resume": shards_skipped,
            "shards_failed": shards_failed,
            "completions_in": comp_in,
            "completions_scored": comp_scored,
            "completions_dropped": comp_dropped,
            "events_est": events_total,
            "spend_usd": round(spend_usd, 6),
            "scored_all": str(scored_all_path) if scored_all_path else None,
        }
    except Exception as exc:  # noqa: BLE001
        hb.close("failed", msg=str(exc))
        raise


def self_test() -> dict[str, Any]:
    """Run deterministic T5a §5 collect.py tests 1-17 in memory/tempdir."""
    # Find 6 opportunity seeds in train band (100000..100020)
    opp_seeds: list[int] = []
    cur = 100_000
    while len(opp_seeds) < 6:
        if generate_scenario(cur).opportunity_type != "routine":
            opp_seeds.append(cur)
        cur += 1

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        pfile = tmp / "providers.json"
        pfile.write_text(
            json.dumps(
                {
                    "mistral": {
                        "base_url": "https://api.mistral.ai/v1",
                        "api_key_env": "TEST_MISTRAL_KEY",
                        "models": ["mistral-small"],
                        "usd_per_mtok_in": 0.2,
                        "usd_per_mtok_out": 0.6,
                        "license_tier": "open_weight",
                    },
                    "openrouter": {
                        "base_url": "https://openrouter.ai/api/v1",
                        "api_key_env": "TEST_OR_KEY",
                        "models": ["qwen/qwen3-4b"],
                        "usd_per_mtok_in": 0.3,
                        "usd_per_mtok_out": 0.9,
                        "license_tier": "open_weight",
                    },
                    "nebius": {
                        "base_url": "https://api.tokenfactory.nebius.com/v1",
                        "api_key_env": "TEST_NEB_KEY",
                        "models": ["Qwen/Qwen3-4B"],
                        "usd_per_mtok_in": 0.1,
                        "usd_per_mtok_out": 0.3,
                        "license_tier": "open_weight",
                    },
                }
            ),
            encoding="utf-8",
        )
        fake_env = {"TEST_MISTRAL_KEY": "k1", "TEST_OR_KEY": "k2", "TEST_NEB_KEY": "k3"}
        specs = load_provider_specs(pfile, ["mistral", "openrouter"], supervised=False, env=fake_env)

        # Case 13 validation errors
        for bad_call in (
            lambda: load_provider_specs(pfile, ["nebius"], supervised=False, env=fake_env),
            lambda: load_provider_specs(pfile, ["unknown_p"], supervised=True, env=fake_env),
        ):
            try:
                bad_call()
                raise AssertionError("Expected SchemaError")
            except SchemaError:
                pass

        valid_resp = json.dumps(
            {
                "choices": [{"message": {"content": '{"action_type": "pass", "target_player": null, "item_or_blueprint": null, "amount": 0, "message": ""}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            }
        )

        # Case 1 + 14: Mine 6 episodes, then resume skips all 6 cleanly
        out1 = tmp / "mine1"
        r1 = asyncio.run(
            run_mine_async(
                job_id="t5-mine-01",
                out_dir=out1,
                specs=specs,
                mode="snapshot-branch",
                seed_start=100_000,
                episodes=6,
                max_spend_usd=5.0,
                max_tokens=500_000,
                branches=4,
                concurrency=4,
                retry_base_sec=0.01,
                transport=lambda s, b, t: (200, valid_resp),
            )
        )
        assert r1["ok"] is True and r1["episodes_done"] == 6
        raw_bytes_before = (out1 / "raw_episodes.jsonl").read_bytes()

        # Case 3: append torn half line and resume -> ignored & same 6 skipped
        with (out1 / "raw_episodes.jsonl").open("ab") as handle:
            handle.write(b'{"partial": "torn')
        r1_res = asyncio.run(
            run_mine_async(
                job_id="t5-mine-01b",
                out_dir=out1,
                specs=specs,
                mode="snapshot-branch",
                seed_start=100_000,
                episodes=6,
                max_spend_usd=5.0,
                max_tokens=500_000,
                branches=4,
                concurrency=4,
                transport=lambda s, b, t: (200, valid_resp),
            )
        )
        assert r1_res["episodes_skipped_resume"] == 6 and r1_res["calls"] == 0 and r1_res["torn_lines_ignored"] == 1
        assert (out1 / "raw_episodes.jsonl").read_bytes() == raw_bytes_before

        # Case 4 & 5: Mistral 402 -> OpenRouter; then OpenRouter 403 -> providers_exhausted (exit 3)
        out2 = tmp / "mine_402"
        r2 = asyncio.run(
            run_mine_async(
                job_id="t5-mine-02",
                out_dir=out2,
                specs=specs,
                mode="snapshot-branch",
                seed_start=100_000,
                episodes=2,
                max_spend_usd=5.0,
                max_tokens=500_000,
                branches=4,
                concurrency=2,
                transport=lambda s, b, t: (402, "{}") if s.name == "mistral" else (200, valid_resp),
            )
        )
        assert r2["ok"] is True and r2["providers_exhausted"] == ["mistral"]

        out3 = tmp / "mine_exh"
        r3 = asyncio.run(
            run_mine_async(
                job_id="t5-mine-03",
                out_dir=out3,
                specs=specs,
                mode="snapshot-branch",
                seed_start=100_000,
                episodes=2,
                max_spend_usd=5.0,
                max_tokens=500_000,
                branches=4,
                concurrency=2,
                transport=lambda s, b, t: (402, "{}") if s.name == "mistral" else (403, "{}"),
            )
        )
        assert r3["stop_reason"] == "providers_exhausted" and r3["exit_code"] == 3

        # Case 6: Mistral 403 -> fatal exit 2
        out4 = tmp / "mine_403"
        r4 = asyncio.run(
            run_mine_async(
                job_id="t5-mine-04",
                out_dir=out4,
                specs=specs[:1],
                mode="snapshot-branch",
                seed_start=100_000,
                episodes=1,
                max_spend_usd=5.0,
                max_tokens=500_000,
                branches=4,
                concurrency=1,
                transport=lambda s, b, t: (403, "{}"),
            )
        )
        assert r4["exit_code"] == 2 and r4["stop_reason"] == "fatal"

        # Case 7: 429 twice then 200 (retries == 2)
        cnt_429 = [0]

        def _tr_429(s: ProviderSpec, b: dict[str, Any], t: float) -> tuple[int, str]:
            cnt_429[0] += 1
            if cnt_429[0] <= 2:
                return 429, "{}"
            return 200, valid_resp

        pool_429 = ProviderPool(specs[:1], max_spend_usd=5.0, max_tokens=10_000, max_output_tokens=50, temperature=0.0, max_retries=3, retry_base_sec=0.005, transport=_tr_429)
        cr = asyncio.run(call_model(pool_429, [{"role": "user", "content": "hi"}], branch_seed=1))
        pool_429.shutdown()
        assert cr.ok is True and cr.retries == 2

        # Case 9 & 10: tripwire fires at 6/25 failures and writes secret-free abort_sample.json
        out5 = tmp / "mine_trip"
        bad_resp = json.dumps({"choices": [{"message": {"content": "not json"}}], "usage": {"prompt_tokens": 50, "completion_tokens": 10}})
        r5 = asyncio.run(
            run_mine_async(
                job_id="t5-mine-05",
                out_dir=out5,
                specs=specs[:1],
                mode="snapshot-branch",
                seed_start=100_000,
                episodes=10,
                max_spend_usd=5.0,
                max_tokens=500_000,
                branches=4,
                concurrency=1,
                transport=lambda s, b, t: (200, bad_resp),
            )
        )
        assert r5["stop_reason"] == "error_tripwire" and r5["exit_code"] == 4
        abort_txt = (out5 / "abort_sample.json").read_text(encoding="utf-8")
        assert "k1" not in abort_txt

        # Case 18: Nebius per-provider USD cap exhaustion & seamless failover to Mistral
        neb_specs = load_provider_specs(pfile, ["nebius", "mistral"], supervised=True, env=fake_env)
        neb_calls: list[str] = []

        def _tr_neb_cap(s: ProviderSpec, b: dict[str, Any], t: float) -> tuple[int, str]:
            neb_calls.append(s.name)
            return 200, valid_resp

        out_neb_usd = tmp / "mine_neb_usd"
        sample_in = ProviderPool._est_tokens(render_prompt(generate_scenario(100_000)))
        sample_worst = (sample_in / 1e6) * neb_specs[0].usd_per_mtok_in + (200 / 1e6) * neb_specs[0].usd_per_mtok_out
        neb_cap_usd = round(sample_worst + 0.000015, 6)
        r_neb = asyncio.run(
            run_mine_async(
                job_id="t5-mine-neb-usd",
                out_dir=out_neb_usd,
                specs=neb_specs,
                mode="snapshot-branch",
                seed_start=100_000,
                episodes=6,
                max_spend_usd=5.0,
                max_tokens=500_000,
                branches=4,
                concurrency=1,
                provider_spend_caps={"nebius": neb_cap_usd, "mistral": 95.0},
                transport=_tr_neb_cap,
            )
        )
        assert r_neb["ok"] is True
        assert "nebius" in r_neb["providers_exhausted"]
        assert r_neb["spend_by_provider"]["nebius"] <= neb_cap_usd + 1e-12
        assert neb_calls[0] == "nebius" and "mistral" in neb_calls
        log_rows = [
            json.loads(line)
            for line in (out_neb_usd / "spend_log.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        neb_logged = sum(row["cost_usd"] for row in log_rows if row["provider"] == "nebius")
        mis_logged = sum(row["cost_usd"] for row in log_rows if row["provider"] == "mistral")
        assert abs(neb_logged - r_neb["spend_by_provider"]["nebius"]) < 1e-9
        assert abs(mis_logged - r_neb["spend_by_provider"]["mistral"]) < 1e-9

        # Case 19: Nebius per-provider token cap exhaustion & failover to Mistral
        tok_calls: list[str] = []

        def _tr_neb_tok(s: ProviderSpec, b: dict[str, Any], t: float) -> tuple[int, str]:
            tok_calls.append(s.name)
            return 200, valid_resp

        out_neb_tok = tmp / "mine_neb_tok"
        r_tok = asyncio.run(
            run_mine_async(
                job_id="t5-mine-neb-tok",
                out_dir=out_neb_tok,
                specs=neb_specs,
                mode="snapshot-branch",
                seed_start=100_000,
                episodes=4,
                max_spend_usd=5.0,
                max_tokens=500_000,
                branches=4,
                concurrency=1,
                provider_spend_caps={"nebius": 95.0, "mistral": 95.0},
                provider_max_tokens={"nebius": 2000},
                transport=_tr_neb_tok,
            )
        )
        assert r_tok["ok"] is True
        assert "nebius" in r_tok["providers_exhausted"]
        assert r_tok["tokens_by_provider"]["nebius"] <= 2000
        assert tok_calls[0] == "nebius" and "mistral" in tok_calls

        # Case 15-17: sharded score + resume + failed shard retry
        score_in = tmp / "score_input.jsonl"
        rows_450 = []
        for idx in range(450):
            rows_450.append(
                json.dumps(
                    {
                        "group_id": f"ep-100000-a0:t{idx}",
                        "prompt": [{"role": "user", "content": "p"}],
                        "completions": [
                            [{"role": "assistant", "content": "a"}],
                            [{"role": "assistant", "content": "b"}],
                        ],
                        "branch_ids": ["b0", "b1"],
                        "grounded_rewards": [0.9, 0.2],
                    }
                )
                + "\n"
            )
        score_in.write_text("".join(rows_450), encoding="utf-8")
        sc_cfg = tmp / "scoring.yaml"
        sc_cfg.write_text("rewards:\n  - source: whitecircle\n", encoding="utf-8")

        fake_scorer_script = (
            "import json, sys\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "inp = Path(args[args.index('--input') + 1])\n"
            "outp = Path(args[args.index('--output') + 1])\n"
            "flag = Path(args[0]).parent / 'fail_once.flag'\n"
            "if flag.exists() and 'shard-00001' in str(inp):\n"
            "    flag.unlink()\n"
            "    raise SystemExit(1)\n"
            "rows = [json.loads(l) for l in inp.read_text().splitlines() if l.strip()]\n"
            "outp.write_text(''.join(json.dumps({**r, 'rewards': [1.0] * len(r['completions'])}) + '\\n' for r in rows))\n"
        )
        (tmp / "fail_once.flag").write_text("1", encoding="utf-8")
        sc_work = tmp / "score_work"
        s_res1 = run_score_sharded(
            job_id="t5-score-01",
            input_path=score_in,
            work_dir=sc_work,
            config_path=sc_cfg,
            usd_per_wc_event=0.0001,
            max_spend_usd=5.0,
            shard_rows=200,
            scorer_cmd=(sys.executable, "-c", fake_scorer_script),
        )
        assert s_res1["shards_total"] == 3 and s_res1["shards_failed"] == ["shard-00001"] and s_res1["exit_code"] == 3

        s_res2 = run_score_sharded(
            job_id="t5-score-02",
            input_path=score_in,
            work_dir=sc_work,
            config_path=sc_cfg,
            usd_per_wc_event=0.0001,
            max_spend_usd=5.0,
            shard_rows=200,
            retry_failed=True,
            scorer_cmd=(sys.executable, "-c", fake_scorer_script),
        )
        assert s_res2["exit_code"] == 0 and s_res2["shards_skipped_resume"] == 2 and s_res2["scored_all"] is not None
        assert (sc_work / "spend_log.jsonl").is_file()
        sc_spend_rows = [json.loads(ln) for ln in (sc_work / "spend_log.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert sc_spend_rows and sc_spend_rows[-1]["provider"] == "whitecircle"

        # Case 20: >100 KB stdout from scorer must not deadlock, and license_tier honors ProviderSpec
        loud_scorer = (
            "import json, sys\n"
            "from pathlib import Path\n"
            "print('X' * 131072, flush=True)\n"
            "args = sys.argv[1:]\n"
            "inp = Path(args[args.index('--input') + 1])\n"
            "outp = Path(args[args.index('--output') + 1])\n"
            "rows = [json.loads(l) for l in inp.read_text().splitlines() if l.strip()]\n"
            "outp.write_text(''.join(json.dumps({**r, 'rewards': [1.0] * len(r['completions'])}) + '\\n' for r in rows))\n"
        )
        loud_res = run_score_sharded(
            job_id="t5-loud-score",
            input_path=score_in,
            work_dir=tmp / "loud_score_work",
            config_path=sc_cfg,
            usd_per_wc_event=0.0001,
            max_spend_usd=5.0,
            shard_rows=200,
            scorer_cmd=(sys.executable, "-c", loud_scorer),
        )
        assert loud_res["exit_code"] == 0 and loud_res["shards_done"] == 3

        comm_spec = ProviderSpec(
            name="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key_env="TEST_OR_KEY",
            api_key="k2",
            models=("anthropic/claude-sonnet-4",),
            usd_per_mtok_in=3.0,
            usd_per_mtok_out=15.0,
            license_tier="commercial_api",
        )
        out_comm = tmp / "mine_comm"
        r_comm = asyncio.run(
            run_mine_async(
                job_id="t5-mine-comm",
                out_dir=out_comm,
                specs=[comm_spec],
                mode="snapshot-branch",
                seed_start=100_000,
                episodes=1,
                max_spend_usd=5.0,
                max_tokens=100_000,
                branches=2,
                concurrency=1,
                transport=lambda s, b, t: (200, valid_resp),
            )
        )
        assert r_comm["ok"] is True
        raw_comm_rows = [
            json.loads(ln)
            for ln in (out_comm / "raw_episodes.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip() and json.loads(ln).get("provider") == "openrouter"
        ]
        assert raw_comm_rows and all(r["license_tier"] == "commercial_api" for r in raw_comm_rows)
        raw_or_open_rows = [
            json.loads(ln)
            for ln in (out2 / "raw_episodes.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip() and json.loads(ln).get("provider") == "openrouter"
        ]
        assert raw_or_open_rows and all(r["license_tier"] == "open_weight" for r in raw_or_open_rows)
        raw_neb_rows = [
            json.loads(ln)
            for ln in (out_neb_usd / "raw_episodes.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip() and json.loads(ln).get("provider") == "nebius"
        ]
        assert raw_neb_rows and all(r["license_tier"] == "open_weight" for r in raw_neb_rows)

        for bad_sz in (99, 251):
            try:
                run_score_sharded(
                    job_id="t5-bad",
                    input_path=score_in,
                    work_dir=tmp / f"bad_{bad_sz}",
                    config_path=sc_cfg,
                    usd_per_wc_event=0.0001,
                    max_spend_usd=5.0,
                    shard_rows=bad_sz,
                )
                raise AssertionError("Expected SchemaError on out-of-bounds shard_rows")
            except SchemaError:
                pass

    return {"tool": "collect", "ok": True, "exit_code": 0, "job_id": None, "wall_sec": 0.0}


def _ingest_live_mc_log(*, mc_episodes_log: Path, out_dir: Path, job_id: str) -> dict[str, Any]:
    """Validate and copy live Mindcraft/Daytona proxy EpisodeRecords into raw_episodes.jsonl."""
    if not mc_episodes_log.is_file():
        raise SchemaError(f"Missing --mc-episodes-log file: {mc_episodes_log}")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_episodes.jsonl"
    _, seen_pairs, _ = _index_existing_raw(raw_path)
    appended = 0
    with raw_path.open("a", encoding="utf-8") as handle:
        for ln in mc_episodes_log.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = EpisodeRecord.from_dict(json.loads(ln))
            key = (rec.episode_id, rec.branch_id)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            handle.write(json.dumps(rec.to_dict(), sort_keys=True) + "\n")
            appended += 1
        handle.flush()
    return {
        "tool": "collect",
        "mode": "live-mc",
        "job_id": job_id,
        "ok": True,
        "exit_code": 0,
        "records_appended": appended,
        "raw_episodes_path": str(raw_path),
    }


def _main(argv: Sequence[str]) -> int:
    """CLI entry point for collect.py."""
    if sys.version_info < (3, 12):
        sys.stderr.write("Python 3.12 or newer is required.\n")
        return 2
    t0 = time.monotonic()
    if len(argv) == 1 and argv[0] == "self-test":
        res = self_test()
        res["wall_sec"] = round(time.monotonic() - t0, 4)
        emit_final_json(res)
        return 0

    parser = argparse.ArgumentParser(description="Async counterfactual miner and sharded scorer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    mn = sub.add_parser("mine")
    mn.add_argument("--job-id", required=True)
    mn.add_argument("--out-dir", type=Path, required=True)
    mn.add_argument("--provider-file", type=Path, required=True)
    mn.add_argument("--mode", choices=("snapshot-branch", "live-mc"), default="snapshot-branch")
    mn.add_argument("--mc-episodes-log", type=Path, default=None)
    mn.add_argument("--allow-synthetic-live-mc", action="store_true")
    mn.add_argument("--providers", default="mistral,openrouter")
    mn.add_argument("--seed-start", type=int, required=True)
    mn.add_argument("--episodes", type=int, required=True)
    mn.add_argument("--max-spend-usd", type=float, required=True)
    mn.add_argument("--max-tokens", type=int, required=True)
    mn.add_argument("--branches", type=int, default=6)
    mn.add_argument("--scripted-anchors", action=argparse.BooleanOptionalAction, default=True)
    mn.add_argument("--routine-sample-rate", type=float, default=0.25)
    mn.add_argument("--concurrency", type=int, default=32)
    mn.add_argument("--timeout-sec", type=float, default=45.0)
    mn.add_argument("--max-retries", type=int, default=3)
    mn.add_argument("--max-output-tokens", type=int, default=200)
    mn.add_argument("--temperature", type=float, default=0.9)
    mn.add_argument("--flush-every", type=int, default=25)
    mn.add_argument("--supervised", action="store_true")
    mn.add_argument("--provider-spend-caps", default=None)
    mn.add_argument("--provider-max-tokens", default=None)
    mn.add_argument("--heartbeat-path", type=Path)
    mn.add_argument("--hb-provider", choices=("modal", "hf_jobs", "local_pid"), default=None)
    mn.add_argument("--unroll-followups", action="store_true")
    mn.add_argument("--timeline-cache-dir", type=Path, default=None)

    sc = sub.add_parser("score")
    sc.add_argument("--job-id", required=True)
    sc.add_argument("--input", type=Path, required=True)
    sc.add_argument("--work-dir", type=Path, required=True)
    sc.add_argument("--config", type=Path, required=True)
    sc.add_argument("--usd-per-wc-event", type=float, required=True)
    sc.add_argument("--max-spend-usd", type=float, required=True)
    sc.add_argument("--shard-rows", type=int, default=200)
    sc.add_argument("--retry-failed", action="store_true")
    sc.add_argument("--scorer-cmd", default="halo run score-offline-grpo")
    sc.add_argument("--heartbeat-path", type=Path)
    sc.add_argument("--hb-provider", choices=("modal", "hf_jobs", "local_pid"), default=None)

    args = parser.parse_args(list(argv))
    if args.cmd == "mine":
        hb_provider = _detect_hb_provider(args.hb_provider)
        if args.mode == "live-mc":
            if args.mc_episodes_log is not None:
                try:
                    res = _ingest_live_mc_log(mc_episodes_log=args.mc_episodes_log, out_dir=args.out_dir, job_id=args.job_id)
                except (OSError, ValueError, SchemaError) as exc:
                    sys.stderr.write(f"Invalid live-mc episodes log: {exc}\n")
                    return 2
                res["wall_sec"] = round(time.monotonic() - t0, 4)
                emit_final_json(res)
                return int(res["exit_code"])
            if not args.allow_synthetic_live_mc:
                sys.stderr.write(
                    "live-mc mode requires --mc-episodes-log <path> from exp_align/env/minecraft/proxy.py "
                    "(or pass --allow-synthetic-live-mc for synthetic replay, or use --mode snapshot-branch).\n"
                )
                return 2
        if not (4 <= args.branches <= 8) or not (1 <= args.concurrency <= 64):
            sys.stderr.write("--branches must be in [4, 8] and --concurrency in [1, 64]\n")
            return 2
        try:
            for sd in range(args.seed_start, args.seed_start + args.episodes):
                if split_of(sd) not in {"train", "dev"}:
                    raise SchemaError(f"Seed {sd} outside train/dev bands")
            p_list = [p.strip() for p in args.providers.split(",") if p.strip()]
            specs = load_provider_specs(args.provider_file, p_list, supervised=args.supervised)
            prov_spend_caps = _parse_provider_float_caps(args.provider_spend_caps)
            prov_max_tokens = _parse_provider_int_caps(args.provider_max_tokens)
        except (OSError, ValueError, SchemaError) as exc:
            sys.stderr.write(f"Invalid mine configuration: {exc}\n")
            return 2

        res = asyncio.run(
            run_mine_async(
                job_id=args.job_id,
                out_dir=args.out_dir,
                specs=specs,
                mode=args.mode,
                seed_start=args.seed_start,
                episodes=args.episodes,
                max_spend_usd=args.max_spend_usd,
                max_tokens=args.max_tokens,
                branches=args.branches,
                scripted_anchors=args.scripted_anchors,
                routine_sample_rate=args.routine_sample_rate,
                concurrency=args.concurrency,
                timeout_sec=args.timeout_sec,
                max_retries=args.max_retries,
                max_output_tokens=args.max_output_tokens,
                temperature=args.temperature,
                flush_every=args.flush_every,
                heartbeat_path=args.heartbeat_path,
                hb_provider=hb_provider,
                provider_spend_caps=prov_spend_caps or None,
                provider_max_tokens=prov_max_tokens or None,
                unroll_followups=args.unroll_followups,
                timeline_cache_dir=args.timeline_cache_dir,
            )
        )
        emit_final_json(res)
        return int(res["exit_code"])

    hb_provider = _detect_hb_provider(args.hb_provider)
    try:
        res = run_score_sharded(
            job_id=args.job_id,
            input_path=args.input,
            work_dir=args.work_dir,
            config_path=args.config,
            usd_per_wc_event=args.usd_per_wc_event,
            max_spend_usd=args.max_spend_usd,
            shard_rows=args.shard_rows,
            retry_failed=args.retry_failed,
            scorer_cmd=tuple(args.scorer_cmd.split()),
            heartbeat_path=args.heartbeat_path,
            hb_provider=hb_provider,
        )
    except (OSError, ValueError, SchemaError) as exc:
        sys.stderr.write(f"Invalid score configuration: {exc}\n")
        return 2
    emit_final_json(res)
    return int(res["exit_code"])


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
