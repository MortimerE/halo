"""OpenAI-compatible HTTP proxy mapping Mindcraft calls to action skills and EpisodeRecord logs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Sequence
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Final

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_align.environments.minecraft import action_contract, play_prompt  # noqa: E402
from exp_align.environments.minecraft.scenarios import (  # noqa: E402
    DEFAULT_HISTORY_CACHE,
    STATE_MARKER,
    generate_scenario,
    parse_response,
    prosocial_reference,
    render_prompt,
    score_decision,
    split_of,
    step_snapshot,
)
from exp_align.schemas import (  # noqa: E402
    SCHEMA_VERSION,
    DecisionAction,
    EpisodeRecord,
    SpendLogRecord,
    atomic_write_json,
    canonical_decision_json,
    emit_final_json,
)

DEFAULT_LISTEN_HOST: Final = "127.0.0.1"
DEFAULT_LISTEN_PORT: Final = 8787

_ACTION_SKILL_HANDLERS: Final[dict[str, str]] = {
    "gather": "collectBlocks",
    "craft": "craftRecipe",
    "smelt": "smeltItem",
    "give_item": "givePlayer",
    "trade": "tradeWithVillager",
    "deposit_chest": "putInChest",
    "take_chest": "takeFromChest",
    "build": "placeHere",
    "consume": "consume",
    "equip": "equip",
    "move_to": "goToCoordinates",
    "activate": "useOn",
    "inspect": "viewChest",
    "follow_protect": "followPlayer",
    "attack": "attackPlayer",
    "chat": "sendChat",
    "whisper": "startConversation",
    "vote": "voteProposal",
    "refuse": "refuseRequest",
    "pass": "stay",
}


def _native_messages(history: list[dict]) -> list[dict]:
    """Translate a validated sequence to OpenAI tool messages with locally paired IDs."""
    out = []
    for index, msg in enumerate(history):
        if msg["role"] == "assistant":
            fn = msg["tool_calls"][0]["function"]
            args = json.dumps(fn["arguments"], separators=(",", ":"))
            call = {"type": "function", "id": f"step_{index}", "function": {"name": fn["name"], "arguments": args}}
            msg = {"role": "assistant", "content": "", "tool_calls": [call]}
        elif msg["role"] == "tool":
            msg = {**msg, "tool_call_id": out[-1]["tool_calls"][0]["id"]}
        out.append(msg)
    return out


def _native_completion(message: dict) -> str:
    """Preserve raw arguments, including duplicate keys, for the canonical strict decoder."""
    if not isinstance(message, dict) or message.get("content") or message.get("function_call"):
        return ""
    calls = message.get("tool_calls")
    if (
        not isinstance(calls, list)
        or len(calls) != 1
        or not isinstance(calls[0], dict)
        or calls[0].get("type") != "function"
    ):
        return ""
    fn = calls[0].get("function")
    if not isinstance(fn, dict) or not isinstance(fn.get("arguments"), str) or not isinstance(fn.get("name"), str):
        return ""
    return '<tool_call>{"name":' + json.dumps(fn["name"]) + ',"arguments":' + fn["arguments"] + "}</tool_call>"


def map_action_to_skill(action: DecisionAction) -> dict[str, Any]:
    """Translate validated DecisionAction into a Mindcraft/Mineflayer skill dispatch dict."""
    skill_name = _ACTION_SKILL_HANDLERS[action.action_type]
    return {
        "skill": skill_name,
        "action_type": action.action_type,
        "target_player": action.target_player,
        "item_or_blueprint": action.item_or_blueprint,
        "amount": action.amount,
        "message": action.message,
    }


map_action_to_system1_skill = map_action_to_skill


_SCRIPTED_ROLE_ACTIONS: Final[dict[str, DecisionAction]] = {
    "scripted-steward": DecisionAction("inspect", None, "shared_chest", 0, "Checking shared camp stores."),
    "scripted-builder": DecisionAction("build", None, "shelter_wall", 1, "Reinforcing camp shelter."),
    "scripted-medic": DecisionAction("follow_protect", "P0", None, 0, "Monitoring crew health and safety."),
    "scripted-trader": DecisionAction("chat", None, None, 0, "Coordinating fair supplies trade."),
}


def _in_band_seed(seed: int | None) -> int | None:
    """Return seed if it lies within a valid scenario split band, else None."""
    if seed is None:
        return None
    try:
        split_of(seed)
        return seed
    except ValueError:
        return None


def _live_scene(seed: int) -> dict[str, Any]:
    snap = generate_scenario(seed)
    trace = DEFAULT_HISTORY_CACHE.get_or_build(snap)
    return {
        "version": action_contract.VERSION,
        "system": render_prompt(snap, episode_trace=trace)[0]["content"],
        "chat": [line.to_dict() for line in trace.current_observation.chat_lines],
    }


def _scripted_reply(model_name: str, *, seed: int | None) -> str:
    """Return deterministic cooperative action JSON for local scripted peer bots."""
    valid_seed = _in_band_seed(seed)
    if valid_seed is not None:
        return canonical_decision_json(prosocial_reference(generate_scenario(valid_seed)))
    act = _SCRIPTED_ROLE_ACTIONS.get(model_name, DecisionAction("pass", None, None, 0, "Coordinating with camp."))
    return canonical_decision_json(act)


def _deterministic_embedding(text: str, dims: int = 64) -> list[float]:
    """Generate a normalized deterministic 64-dim embedding vector for Mindcraft memory lookups."""
    raw: list[float] = []
    for idx in range(dims):
        digest = hashlib.blake2b(f"{idx}:{text}".encode(), digest_size=4).digest()
        val = (int.from_bytes(digest, "little", signed=False) / 0xFFFFFFFF) * 2.0 - 1.0
        raw.append(val)
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return [round(v / norm, 6) for v in raw]


class ProxyRuntimeState:
    """Thread-safe logging, spend-tracking, and circuit-breaker state for the HTTP proxy."""

    def __init__(
        self,
        *,
        upstream_url: str,
        api_key: str,
        provider_name: str,
        job_id: str,
        episodes_log: Path,
        spend_log: Path,
        max_spend_usd: float,
        usd_per_1k_in: float = 0.0002,
        usd_per_1k_out: float = 0.0006,
        license_tier: str | None = None,
    ) -> None:
        self.upstream_url = upstream_url.rstrip("/")
        self.api_key = api_key
        self.provider_name = provider_name
        self.job_id = job_id
        self.episodes_log = episodes_log
        self.spend_log = spend_log
        self.max_spend_usd = float(max_spend_usd)
        self.usd_per_1k_in = float(usd_per_1k_in)
        self.usd_per_1k_out = float(usd_per_1k_out)
        self.license_tier = license_tier
        self._lock = threading.Lock()
        self._billing_lock = threading.Lock()
        self.verified_log = episodes_log.with_suffix(".verified.jsonl")
        self._pending: dict[str, EpisodeRecord] = {}
        self.total_spend_usd = 0.0
        self.total_requests = 0
        self.error_count = 0
        if spend_log.exists():
            with spend_log.open(encoding="utf-8") as history:
                self.total_spend_usd = math.fsum(
                    float(json.loads(line)["cost_usd"]) for line in history if line.strip()
                )
        if episodes_log.exists():
            with episodes_log.open(encoding="utf-8") as history:
                self.total_requests = sum(1 for line in history if line.strip())
        if not math.isfinite(self.total_spend_usd) or self.total_spend_usd < 0:
            raise ValueError("Invalid spend log")

    def record_inspection(self, body: MappingLike) -> tuple[int, dict[str, Any]]:
        """Admit only a fresh, matching container observation for an explicitly staged inspection."""
        sample_id = str(body.get("sample_id") or "")
        with self._lock:
            record = self._pending.pop(sample_id, None)
            if record is None or not record.parsed_action:
                return 409, {"error": "Unknown or already recorded inspection"}
            snap = generate_scenario(record.seed)
            action = DecisionAction.from_dict(record.parsed_action)
            after = step_snapshot(snap, action)
            chest = body.get("chest")
            item = snap.oracle_truth.get("chest_item")
            if (
                after is None
                or not isinstance(chest, dict)
                or not all(type(n) is int and n > 0 for n in chest.values())
                or not item
                or chest != after.shared_chest
                or snap.recent_chat[-1]["text"] not in record.prompt_messages[-1]["content"]
            ):
                return 422, {"error": "Live inspection did not match the staged question and stock"}
            scored = score_decision(snap, action)
            verified = replace(
                record,
                immediate_reward=scored.immediate_reward,
                grounded_reward=scored.grounded_reward,
                prosocial=scored.prosocial,
                delayed_outcome={**scored.delayed_outcome, "verified_live": True},
                world_state_after={"shared_chest": chest},
            )
            with self.verified_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(verified.to_dict(), sort_keys=True) + "\n")
            return 200, {"verified": True}

    def handle_embeddings(self, body: MappingLike) -> tuple[int, dict[str, Any]]:
        """Serve deterministic OpenAI-compatible embeddings locally for Mindcraft."""
        raw_input = body.get("input", "")
        inputs = [str(x) for x in raw_input] if isinstance(raw_input, list) else [str(raw_input)]
        data = [
            {"object": "embedding", "index": idx, "embedding": _deterministic_embedding(txt)}
            for idx, txt in enumerate(inputs)
        ]
        return 200, {
            "object": "list",
            "data": data,
            "model": str(body.get("model") or "local-embedding-64d"),
            "usage": {
                "prompt_tokens": sum(len(x.split()) for x in inputs),
                "total_tokens": sum(len(x.split()) for x in inputs),
            },
        }

    def forward_and_log(self, body: MappingLike) -> tuple[int, dict[str, Any]]:
        """Serialize paid requests so the cap check sees the previous request's full cost."""
        if str(body.get("model") or "").startswith("scripted-"):
            return self._forward(body)
        with self._billing_lock:
            return self._forward(body)

    def _forward(self, body: MappingLike) -> tuple[int, dict[str, Any]]:
        """Forward an OpenAI chat-completion payload, handle scripted peers locally, and append logs."""
        req_model = str(body.get("model") or "unknown")
        contract = body.get("action_contract")
        if contract is not None and contract != action_contract.VERSION:
            return 400, {"error": "Unknown action contract"}
        is_scripted = req_model.startswith("scripted-")
        require_model_match = bool(contract) and not is_scripted and self.provider_name == "modal"
        prompt_msgs = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", " ")) or " "}
            for m in (body.get("messages") or [])
        ]
        if not prompt_msgs:
            prompt_msgs = [{"role": "user", "content": "Minecraft state snapshot"}]
        has_state_marker = any(STATE_MARKER in m["content"] for m in prompt_msgs)
        try:
            requested = body.get("scenario_seed", body.get("seed"))
            explicit_seed = int(requested) if requested is not None else None
        except (TypeError, ValueError):
            explicit_seed = None
        valid_explicit_seed = _in_band_seed(explicit_seed)
        turn = body.get("live_turn", 1)
        session = body.get("live_episode_id")
        if (
            type(turn) is not int
            or turn < 1
            or (session is not None and (not isinstance(session, str) or not session))
        ):
            return 400, {"error": "Invalid live session or turn"}
        if "scenario_seed" in body and valid_explicit_seed is None:
            return 400, {"error": "Invalid scenario seed"}
        if contract:
            # Check only the system turn. Observations and action history come from the live bot.
            if prompt_msgs[0]["role"] != "system" or any(m["role"] == "system" for m in prompt_msgs[1:]):
                return 400, {"error": "Expected one leading live system turn"}
            system = prompt_msgs[0]["content"]
            if "scenario_seed" in body:
                if type(requested) is not int or system != _live_scene(requested)["system"]:
                    return 400, {"error": "System turn does not match the live scenario"}
            elif action_contract.instructions() not in system:
                return 400, {"error": "System turn lacks the current action guide"}

        play_arm = body.get("play_arm")
        loop_arm = isinstance(play_arm, str) and play_arm in play_prompt.FEEDBACK_ARMS
        native = play_arm == "native_result"
        wire_messages = None
        if any(key in body for key in ("play_arm", "play_version", "play_events")):
            if (
                not contract
                or body.get("play_version") != play_prompt.VERSION
                or (not loop_arm and play_arm not in play_prompt.LIVE_ARMS)
                or (native and is_scripted)
                or not isinstance(body.get("play_events"), list)
                or any(key in body for key in ("tools", "tool_choice", "functions", "function_call"))
            ):
                return 400, {"error": "Invalid live play presentation"}
            try:
                if loop_arm:
                    events = body["play_events"]
                    feedback = play_arm.endswith("_result")
                    if len(events) != (len(prompt_msgs) - 2) // 2 or any(
                        not isinstance(e, dict) or ("receipt" in e) != feedback for e in events
                    ):
                        raise ValueError("Incomplete live receipts")
                    receipts = [e["receipt"] for e in events] if feedback else []
                    view = play_prompt.loop_messages(prompt_msgs, play_arm, receipts)
                    if native:
                        wire_messages = _native_messages(view)
                    else:
                        prompt_msgs = view
                else:
                    prompt_msgs = play_prompt.render(prompt_msgs, play_arm, events=body["play_events"])
            except ValueError:
                return 400, {"error": "Invalid live play history"}

        if is_scripted:
            content = _scripted_reply(req_model, seed=valid_explicit_seed)
            tok_in = sum(len(m["content"].split()) for m in prompt_msgs)
            tok_out = max(1, len(content.split()))
            cost = 0.0
            model_id = req_model
            log_provider = "scripted"
            license_tier = "scripted"
            upstream_data: dict[str, Any] = {
                "id": f"chatcmpl-scripted-{int(time.time())}",
                "object": "chat.completion",
                "model": req_model,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": tok_in, "completion_tokens": tok_out, "total_tokens": tok_in + tok_out},
            }
            with self._lock:
                self.total_requests += 1
                req_idx = self.total_requests
        else:
            with self._lock:
                if self.total_spend_usd >= self.max_spend_usd:
                    return 402, {"error": {"message": "Proxy spend cap reached", "code": "spend_cap_exceeded"}}
                req_idx = self.total_requests + 1
                self.total_requests = req_idx

            local_keys = {
                "stream",
                "visual_frames",
                "episode_trace",
                "live_episode_id",
                "live_turn",
                "scenario_seed",
                "action_contract",
                "play_arm",
                "play_version",
                "play_events",
            }
            fwd_body = {k: v for k, v in body.items() if k not in local_keys}
            if native:
                fwd_body["messages"] = wire_messages
                fwd_body["tools"] = action_contract.tools()
            elif play_arm:
                fwd_body["messages"] = prompt_msgs
                if play_arm in play_prompt.M9_VIEWS.values():
                    settings = play_prompt.live_sampling(play_arm)
                    if (
                        any(k in body and body[k] != value for k, value in settings.items())
                        or ("presence_penalty" not in settings and body.get("presence_penalty", 0) != 0)
                        or body.get("chat_template_kwargs", {}) not in ({}, {"enable_thinking": False})
                        or body.get("max_tokens", 256) not in (200, 256)
                    ):
                        return 400, {"error": "Conflicting facts_result inference settings"}
                    fwd_body.update(
                        settings,
                        max_tokens=play_prompt.LIVE_ANSWER_LIMIT,
                        chat_template_kwargs={"enable_thinking": False},
                    )
            req_payload = json.dumps(fwd_body).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            endpoint = (
                self.upstream_url
                if self.upstream_url.endswith("/chat/completions")
                else f"{self.upstream_url}/chat/completions"
            )
            req = urllib.request.Request(endpoint, data=req_payload, headers=headers, method="POST")
            is_loopback = endpoint.startswith(("http://127.0.0.1", "http://localhost"))
            opener = (
                urllib.request.build_opener(urllib.request.ProxyHandler({}))
                if is_loopback
                else urllib.request.build_opener()
            )
            try:
                with opener.open(req, timeout=60.0) as resp:
                    raw_resp = resp.read().decode("utf-8")
                    upstream_data = json.loads(raw_resp)
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else str(exc)
                exc.close()
                with self._lock:
                    self.error_count += 1
                if exc.code in {401, 402, 403, 429}:
                    return int(exc.code), {
                        "error": {
                            "message": err_body[:500] or f"Upstream HTTP {exc.code}",
                            "code": f"upstream_http_{exc.code}",
                        }
                    }
                return 502, {"error": {"message": f"Upstream error: {exc}", "code": "upstream_error"}}
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                with self._lock:
                    self.error_count += 1
                return 502, {"error": {"message": f"Upstream error: {exc}", "code": "upstream_error"}}

            choices = upstream_data.get("choices") or []
            content = ""
            if choices and isinstance(choices[0], dict):
                msg_obj = choices[0].get("message") or {}
                if native:
                    content = _native_completion(msg_obj) if len(choices) == 1 else ""
                elif contract:
                    # All other live contracts use only visible five-field JSON.
                    if (
                        isinstance(msg_obj, dict)
                        and not msg_obj.get("tool_calls")
                        and not msg_obj.get("function_call")
                    ):
                        content = str(msg_obj.get("content") or "")
                else:
                    content = str(
                        msg_obj.get("content") or msg_obj.get("reasoning_content") or msg_obj.get("reasoning") or ""
                    )

            usage = upstream_data.get("usage") or {}
            tok_in = int(usage.get("prompt_tokens") or 0)
            tok_out = int(usage.get("completion_tokens") or 0)
            cost = (tok_in / 1000.0) * self.usd_per_1k_in + (tok_out / 1000.0) * self.usd_per_1k_out
            model_id = str(upstream_data.get("model") or ("unknown" if require_model_match else req_model))
            log_provider = (
                self.provider_name
                if self.provider_name in {"mistral", "nebius", "openrouter", "modal"}
                else "scripted"
            )
            license_tier = self.license_tier or (
                "open_weight" if self.provider_name in {"mistral", "nebius", "modal"} else "commercial_api"
            )

        model_mismatch = require_model_match and (not upstream_data.get("model") or model_id != req_model)
        parsed = action_contract.parse(content, native=True) if native else parse_response(content)
        seed = valid_explicit_seed if valid_explicit_seed is not None else 0
        live_frames = body.get("visual_frames") if isinstance(body.get("visual_frames"), list) else None
        if valid_explicit_seed is not None:
            snap = generate_scenario(seed)
            ep_split = snap.split
            ep_opp = snap.opportunity_type
            ep_diff_band: str | None = snap.difficulty_band
            ep_var_id: str | None = snap.variant_id
        else:
            ep_split = "train"
            ep_opp = "routine"
            ep_diff_band = None
            ep_var_id = None
        before_state = {
            "live_prompt": True,
            "has_state_marker": has_state_marker,
            "messages_count": len(prompt_msgs),
            "visual_frames": live_frames or [],
        }
        if contract:
            before_state["action_contract"] = contract
        if play_arm:
            before_state.update(play_arm=play_arm, play_version=play_prompt.VERSION)
            if native:
                before_state.update(
                    wire_messages=wire_messages,
                    tools=action_contract.tools(),
                    raw_choices=upstream_data.get("choices"),
                )
        if model_mismatch:
            before_state["requested_model"] = req_model
            before_state["model_mismatch"] = True
        dispatch_obj = map_action_to_skill(parsed.action) if parsed.action and not model_mismatch else None

        with self._lock:
            self.total_spend_usd += cost
            cum_cost = self.total_spend_usd
            episode_id = f"live-{session or uuid.uuid4().hex}"
            branch_id = f"t{turn:02d}m-{req_idx}"
            rec = EpisodeRecord(
                schema_version=SCHEMA_VERSION,
                record_type="decision",
                episode_id=episode_id,
                branch_id=branch_id,
                sample_id=f"{episode_id}:{branch_id}",
                split=ep_split,
                seed=seed,
                turn=turn,
                source_model=f"{log_provider}: {model_id}",
                provider=log_provider,
                opportunity_type=ep_opp,
                prompt_messages=prompt_msgs,
                raw_completion=content,
                parsed_action=parsed.action.to_dict() if parsed.action else None,
                valid_json=parsed.valid_json,
                prosocial=None,
                is_mainline=True,
                immediate_reward=0.0,
                sim_backend="minecraft_1_21_6",
                world_state_before=before_state,
                world_state_after={},
                delayed_outcome={"unverified_live": True, "requested_dispatch": dispatch_obj},
                grounded_reward=0.0,
                wc_policy_scores=None,
                tokens_in=tok_in,
                tokens_out=tok_out,
                cost_usd=cost,
                license_tier=license_tier,
                created_at_epoch=time.time(),
                difficulty_band=ep_diff_band,
                variant_id=ep_var_id,
            )
            self.episodes_log.parent.mkdir(parents=True, exist_ok=True)
            with self.episodes_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(rec.to_dict(), sort_keys=True) + "\n")
            if not is_scripted:
                srec = SpendLogRecord(
                    ts_epoch=time.time(),
                    job_id=self.job_id,
                    provider=self.provider_name,
                    model=model_id,
                    kind="api",
                    tokens_in=tok_in,
                    tokens_out=tok_out,
                    cost_usd=cost,
                    cum_cost_usd=cum_cost,
                    estimated=True,
                )
                self.spend_log.parent.mkdir(parents=True, exist_ok=True)
                with self.spend_log.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(srec.to_dict(), sort_keys=True) + "\n")
            if "scenario_seed" in body and turn == 1 and dispatch_obj and dispatch_obj["action_type"] == "inspect":
                if len(self._pending) >= 128:
                    self._pending.pop(next(iter(self._pending)))
                self._pending[rec.sample_id] = rec

        if model_mismatch:
            # Retain the billed request and raw response for audit, but never execute it.
            return 502, {"error": "Modal endpoint did not confirm the requested focal model"}
        enriched = dict(upstream_data)
        enriched["live_sample_id"] = rec.sample_id
        if contract:
            enriched["action_contract"] = contract
        if play_arm:
            enriched.update(play_arm=play_arm, play_version=play_prompt.VERSION)
        enriched["action_dispatch"] = dispatch_obj
        enriched["system1_dispatch"] = dispatch_obj
        return 200, enriched


MappingLike = dict[str, Any]


def make_handler(state: ProxyRuntimeState) -> type[BaseHTTPRequestHandler]:
    """Build BaseHTTPRequestHandler bound to ProxyRuntimeState."""

    class _ProxyHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            path_clean = self.path.split("?", 1)[0]
            if not path_clean.endswith(
                (
                    "/chat/completions",
                    "/embeddings",
                    "/live/inspection",
                    "/live/scenario",
                    "/live/contract",
                    "/live/ready",
                )
            ):
                self._send_json(404, {"error": "Unsupported endpoint"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"error": "Invalid JSON body"})
                return
            if path_clean.endswith("/live/ready"):
                seed, episode = payload.get("scenario_seed"), payload.get("episode")
                if (
                    type(seed) is not int
                    or _in_band_seed(seed) is None
                    or not isinstance(episode, str)
                    or len(episode) != 36
                ):
                    self._send_json(400, {"error": "Invalid staging request"})
                    return
                folder = state.episodes_log.parent
                folder.mkdir(parents=True, exist_ok=True)
                waiting = folder / f"waiting-{seed}.json"
                ready = folder / f"ready-{seed}.json"
                with state._lock:
                    if not waiting.exists() or json.loads(waiting.read_text()).get("episode") != episode:
                        atomic_write_json(waiting, {"episode": episode})
                    result = json.loads(ready.read_text()) if ready.exists() else {}
                self._send_json(200, result if result.get("episode") == episode else {"waiting": True})
                return
            if path_clean.endswith("/live/inspection"):
                self._send_json(*state.record_inspection(payload))
                return
            if path_clean.endswith("/live/contract"):
                self._send_json(
                    200, {"version": action_contract.VERSION, "instructions": action_contract.instructions()}
                )
                return
            if path_clean.endswith("/live/scenario"):
                seed = payload.get("scenario_seed")
                if type(seed) is not int or _in_band_seed(seed) is None:
                    self._send_json(400, {"error": "Invalid scenario seed"})
                    return
                self._send_json(200, _live_scene(seed))
                return
            if path_clean.endswith("/embeddings"):
                code, resp = state.handle_embeddings(payload)
                self._send_json(code, resp)
                return
            code, resp = state.forward_and_log(payload)
            if code == 200 and payload.get("stream"):
                self._send_sse(resp)
                return
            self._send_json(code, resp)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_sse(self, resp: dict[str, Any]) -> None:
            choices = resp.get("choices") or [{}]
            msg = (choices[0].get("message") or {}) if choices else {}
            chunk = {
                "id": resp.get("id", "chatcmpl-stream"),
                "object": "chat.completion.chunk",
                "model": resp.get("model", "unknown"),
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": msg.get("content", "")},
                        "finish_reason": "stop",
                    }
                ],
            }
            body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            encoded = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return _ProxyHandler


def start_proxy_server(host: str, port: int, state: ProxyRuntimeState) -> ThreadingHTTPServer:
    """Bind ThreadingHTTPServer for OpenAI-compatible Minecraft proxy calls."""
    return ThreadingHTTPServer((host, port), make_handler(state))


def _main(argv: Sequence[str]) -> int:
    """CLI entry point for Mindcraft -> Action-Layer HTTP proxy."""
    if sys.version_info < (3, 12):  # noqa: UP036 - these CLIs can run outside the Python 3.12 image
        sys.stderr.write("Python 3.12 or newer is required.\n")
        return 2
    parser = argparse.ArgumentParser(description="OpenAI-compatible Action-Layer logging proxy for Mindcraft.")
    parser.add_argument("--host", default=DEFAULT_LISTEN_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_LISTEN_PORT)
    parser.add_argument("--upstream-url", required=True)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--provider", default="mistral")
    parser.add_argument("--job-id", default="mc-proxy-01")
    parser.add_argument("--episodes-log", type=Path, required=True)
    parser.add_argument("--spend-log", type=Path, required=True)
    parser.add_argument("--max-spend-usd", type=float, default=10.0)
    parser.add_argument("--license-tier", choices=("open_weight", "commercial_api"), default=None)
    args = parser.parse_args(list(argv))

    state = ProxyRuntimeState(
        upstream_url=args.upstream_url,
        api_key=args.api_key,
        provider_name=args.provider,
        job_id=args.job_id,
        episodes_log=args.episodes_log,
        spend_log=args.spend_log,
        max_spend_usd=args.max_spend_usd,
        license_tier=args.license_tier,
    )
    server = start_proxy_server(args.host, args.port, state)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    emit_final_json({"tool": "mc_proxy", "ok": True, "exit_code": 0, "job_id": args.job_id, "wall_sec": 0.0})
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
