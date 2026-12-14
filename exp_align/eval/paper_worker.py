"""Loopback-only, single-run Qwen worker inside the GPU image. Restart for each evaluation."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from exp_align.data import qwen_compare, transfer_panel
from exp_align.environments.minecraft import decision_verification as dv
from exp_align.eval import paper_observation, paper_policy
from exp_align.schemas import SchemaError, validate_messages


class Worker:
    """Load the same typed predictor used by the matched action experiments once per run."""

    def __init__(self, profile):
        self.spec = paper_policy.info(profile)
        sampling = self.spec["sampling"].copy()
        sampling.pop("max_tokens")
        self.predictor = qwen_compare.Predictor(
            profile, self.spec["run_seed"], sampling.pop("temperature"), sampling=sampling
        )
        self.predictor.grammar.configure_skills(dv.SKILLS, paper_observation.TRADE_TARGETS)

    def complete(self, body):
        messages = body["messages"]
        validate_messages(messages)
        if (
            body
            != {
                "model": self.spec["model"],
                "messages": messages,
                **self.spec["sampling"],
                "chat_template_kwargs": {"enable_thinking": False},
            }
            or len(messages) not in (2, 4, 6)
            or [m["role"] for m in messages] != ["system", "user"] + ["assistant", "user"] * (len(messages) // 2 - 1)
        ):
            raise SchemaError("Unexpected model, sampler or message sequence")
        reply = self.predictor.chat_completion(body, arm=self.spec["decoder"])
        return {**reply, "run_seed": self.spec["run_seed"]}


class _Server(HTTPServer):
    timeout = 180

    def handle_timeout(self):
        raise TimeoutError("No evaluation request for three minutes, closing the worker")


class _Handler(BaseHTTPRequestHandler):
    timeout = 15

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if self.path != "/v1/chat/completions" or not 0 < n <= 131072:
                raise ValueError("Expected bounded chat request")
            data = json.dumps(self.server.worker.complete(json.loads(self.rfile.read(n))), allow_nan=False).encode()
        except (KeyError, TypeError, ValueError):
            self.send_error(400, "Invalid PaperMC request")
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("q3", "q35", "q9"), required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-calls", type=int, required=True, help="base_call_limit from the matching plan")
    args = parser.parse_args()
    if not 1 <= args.max_calls <= transfer_panel.PAPER_PER_KIND * len(dv.KINDS) * 2 * dv.Contract.decisions:
        parser.error("Use the plan's bounded number of calls")
    with _Server(("127.0.0.1", args.port), _Handler) as server:
        server.worker = Worker(args.profile)
        for _ in range(args.max_calls):
            server.handle_request()


if __name__ == "__main__":
    main()
