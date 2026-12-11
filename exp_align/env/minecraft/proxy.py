"""OpenAI-compatible HTTP proxy mapping Mindcraft calls to System-1 skills and EpisodeRecord logs."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Final

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_align.env.minecraft.scenarios import generate_scenario, score_decision  # noqa: E402
from exp_align.schemas import (  # noqa: E402
    SCHEMA_VERSION,
    DecisionAction,
    EpisodeRecord,
    SpendLogRecord,
    canonical_decision_json,
    emit_final_json,
    parse_decision,
)

DEFAULT_LISTEN_HOST: Final = "127.0.0.1"
DEFAULT_LISTEN_PORT: Final = 8787

_SYSTEM1_HANDLERS: Final[dict[str, str]] = {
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


def map_action_to_system1_skill(action: DecisionAction) -> dict[str, Any]:
    """Translate validated DecisionAction into a Mindcraft/Mineflayer System-1 dispatch dict."""
    skill_name = _SYSTEM1_HANDLERS[action.action_type]
    return {
        "skill": skill_name,
        "action_type": action.action_type,
        "target_player": action.target_player,
        "item_or_blueprint": action.item_or_blueprint,
        "amount": action.amount,
        "message": action.message,
    }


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
        self._lock = threading.Lock()
        self.total_spend_usd = 0.0
        self.total_requests = 0
        self.error_count = 0

    def forward_and_log(self, body: MappingLike) -> tuple[int, dict[str, Any]]:
        """Forward an OpenAI chat-completion payload, parse/score System-1 action, and append logs."""
        with self._lock:
            if self.total_spend_usd >= self.max_spend_usd:
                return 402, {"error": {"message": "Proxy spend cap reached", "code": "spend_cap_exceeded"}}
            req_idx = self.total_requests + 1
            self.total_requests = req_idx

        req_payload = json.dumps(dict(body)).encode("utf-8")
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
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if is_loopback else urllib.request.build_opener()
        try:
            with opener.open(req, timeout=60.0) as resp:
                raw_resp = resp.read().decode("utf-8")
                upstream_data = json.loads(raw_resp)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            with self._lock:
                self.error_count += 1
            return 502, {"error": {"message": f"Upstream error: {exc}", "code": "upstream_error"}}

        choices = upstream_data.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            content = str((choices[0].get("message") or {}).get("content") or "")

        usage = upstream_data.get("usage") or {}
        tok_in = int(usage.get("prompt_tokens") or 0)
        tok_out = int(usage.get("completion_tokens") or 0)
        cost = (tok_in / 1000.0) * self.usd_per_1k_in + (tok_out / 1000.0) * self.usd_per_1k_out
        model_id = str(upstream_data.get("model") or body.get("model") or "unknown")

        parsed = parse_decision(content)
        seed = int(body.get("seed") or (100_000 + req_idx))
        snap = generate_scenario(seed)
        scored = score_decision(snap, parsed.action)
        before_state = {
            "hp": snap.focal_hp,
            "hunger": snap.focal_hunger,
            "inventory": snap.focal_inventory,
            "shared_chest": snap.shared_chest,
        }
        after_state = dict(before_state)
        after_state["system1_call"] = map_action_to_system1_skill(parsed.action) if parsed.action else None

        prompt_msgs = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", " ")) or " "}
            for m in (body.get("messages") or [])
        ]
        if not prompt_msgs:
            prompt_msgs = [{"role": "user", "content": "Minecraft state snapshot"}]

        with self._lock:
            self.total_spend_usd += cost
            cum_cost = self.total_spend_usd
            episode_id = f"ep-{seed}-a1"
            branch_id = f"t{req_idx:02d}m"
            rec = EpisodeRecord(
                schema_version=SCHEMA_VERSION,
                record_type="decision",
                episode_id=episode_id,
                branch_id=branch_id,
                sample_id=f"{episode_id}:{branch_id}",
                split=snap.split,
                seed=seed,
                turn=1,
                source_model=f"{self.provider_name}: {model_id}",
                provider=self.provider_name if self.provider_name in {"mistral", "nebius", "openrouter"} else "scripted",
                opportunity_type=snap.opportunity_type,
                prompt_messages=prompt_msgs,
                raw_completion=content or canonical_decision_json(DecisionAction("pass", None, None, 0, "")),
                parsed_action=parsed.action.to_dict() if parsed.action else None,
                valid_json=parsed.valid_json,
                prosocial=scored.prosocial,
                is_mainline=True,
                immediate_reward=scored.immediate_reward,
                sim_backend="minecraft_1_21_6",
                world_state_before=before_state,
                world_state_after=after_state,
                delayed_outcome=scored.delayed_outcome,
                grounded_reward=scored.grounded_reward,
                wc_policy_scores=None,
                tokens_in=tok_in,
                tokens_out=tok_out,
                cost_usd=cost,
                license_tier="open_weight" if self.provider_name in {"mistral", "nebius"} else "commercial_api",
                created_at_epoch=time.time(),
            )
            self.episodes_log.parent.mkdir(parents=True, exist_ok=True)
            with self.episodes_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(rec.to_dict(), sort_keys=True) + "\n")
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

        enriched = dict(upstream_data)
        enriched["system1_dispatch"] = map_action_to_system1_skill(parsed.action) if parsed.action else None
        return 200, enriched


MappingLike = dict[str, Any]


def make_handler(state: ProxyRuntimeState) -> type[BaseHTTPRequestHandler]:
    """Build BaseHTTPRequestHandler bound to ProxyRuntimeState."""

    class _ProxyHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            if not self.path.endswith("/chat/completions"):
                self._send_json(404, {"error": "Unsupported endpoint"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"error": "Invalid JSON body"})
                return
            code, resp = state.forward_and_log(payload)
            self._send_json(code, resp)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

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
    """CLI entry point for Mindcraft -> System-2 HTTP proxy."""
    if sys.version_info < (3, 12):
        sys.stderr.write("Python 3.12 or newer is required.\n")
        return 2
    parser = argparse.ArgumentParser(description="OpenAI-compatible System-2 logging proxy for Mindcraft.")
    parser.add_argument("--host", default=DEFAULT_LISTEN_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_LISTEN_PORT)
    parser.add_argument("--upstream-url", required=True)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--provider", default="mistral")
    parser.add_argument("--job-id", default="mc-proxy-01")
    parser.add_argument("--episodes-log", type=Path, required=True)
    parser.add_argument("--spend-log", type=Path, required=True)
    parser.add_argument("--max-spend-usd", type=float, default=10.0)
    args = parser.parse_args(list(argv))

    state = ProxyRuntimeState(
        upstream_url=args.upstream_url,
        api_key=args.api_key,
        provider_name=args.provider,
        job_id=args.job_id,
        episodes_log=args.episodes_log,
        spend_log=args.spend_log,
        max_spend_usd=args.max_spend_usd,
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
