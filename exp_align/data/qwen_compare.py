"""Pinned M6 model profiles and one shared action generator for diagnostics and live clients."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

from exp_align.data import qwen_mining as qm
from exp_align.data.action_decode import ActionProcessor, Grammar
from exp_align.environments.minecraft import action_contract as ac
from exp_align.eval import run_eval
from exp_align.schemas import MODEL_PRESETS, SchemaError

THINK_LIMIT = 512
ANSWER_LIMIT = 200
PRESENTATION = "inventory_result"
ARMS = ("plain", "typed")


@dataclass(frozen=True)
class Profile:
    preset: str
    thinking: bool
    minutes: int

    @property
    def model(self):
        if self.preset == "qwen35-9b":
            return "Qwen/Qwen3.5-9B"
        return MODEL_PRESETS[self.preset].hub_id

    @property
    def revision(self):
        if self.preset == "qwen35-9b":
            return "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
        return MODEL_PRESETS[self.preset].revision or qm.REVISION

    @property
    def cap(self):
        return self.minutes / 10

    def render(self, tokenizer, messages):
        # Same text template on the two pinned dense 3.5 models. Verify it after rendering.
        template = "qwen35-4b" if self.preset == "qwen35-9b" else self.preset
        kwargs = {"enable_thinking": self.thinking} if template == "qwen35-4b" else {}
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
        qm.check_template(messages, text, preset=template, thinking=self.thinking)
        return text


PROFILES = {
    "q3": Profile("qwen3-4b", False, 4),
    "q35": Profile("qwen35-4b", False, 4),
    "q35think": Profile("qwen35-4b", True, 7),
}
DIAGNOSTIC_PROFILES = {**PROFILES, "q9": Profile("qwen35-9b", False, 7)}


@dataclass(frozen=True)
class Study:
    profile: str
    arms: tuple[str, ...]
    minutes: int
    offset: int = 0

    @property
    def cap(self):
        return self.minutes / 10


STUDIES = {
    **{name: Study(name, ARMS, p.minutes) for name, p in PROFILES.items()},
    "tail35": Study("q35", ARMS, 6, 10),
    "access3": Study("q3", ("typed",), 3),
    "access35": Study("q35", ("typed",), 6),
    **{
        f"confirm-{name}-{decoder}-{shard}": Study(name, (decoder,), 7)
        for name in ("q3", "q35")
        for decoder in ARMS
        for shard in ("a", "b")
    },
}


def split_output(ids, tokenizer, eos, think_end):
    """Return only the visible reply and token accounting. Never turn a thought into an action."""
    end = next((i for i, t in enumerate(ids) if t in eos), len(ids))
    ids = ids[:end]
    start = 0
    if think_end is not None:
        if think_end not in ids:
            return "", end, end, True
        start = ids.index(think_end) + 1
        if start > THINK_LIMIT:
            raise SchemaError("Thinking budget exceeded")
    if end - start > ANSWER_LIMIT:
        raise SchemaError("Answer budget exceeded")
    raw = tokenizer.decode(ids[start:], skip_special_tokens=False)
    return raw, end, start, False


def field_errors(result):
    """Track the M5 failures without crediting or repairing invalid responses."""
    obj = {}
    if not result["parsed"]:
        try:
            attempt = json.loads(result["raw"])
            if isinstance(attempt, dict):
                obj = attempt
        except (ValueError, RecursionError):
            pass
    return {
        "trade_target_errors": int(obj.get("action_type") == "trade" and obj.get(ac.TARGET) not in ac.TRADE_NPCS),
        "inspect_missing_object": int(obj.get("action_type") == "inspect" and not obj.get(ac.ITEM)),
        "zero_withdrawal": int(obj.get("action_type") == "take_chest" and obj.get(ac.COUNT) == 0),
    }


def check_usage(suite, reply):
    if len(reply) != 6:
        raise SchemaError("Missing M6 usage receipt")
    raw, nin, nout, reasoning, unclosed, elapsed = reply
    thinking = DIAGNOSTIC_PROFILES[suite].thinking
    if (
        not isinstance(raw, str)
        or type(unclosed) is not bool
        or any(type(n) is not int or n < 0 for n in (nin, nout, reasoning, elapsed))
        or not 0 < nin <= qm.TOKEN_LIMIT - ANSWER_LIMIT - (THINK_LIMIT if thinking else 0)
        or reasoning > THINK_LIMIT
        or not 0 <= nout - reasoning <= ANSWER_LIMIT
        or (not thinking and (reasoning or unclosed))
        or (thinking and not unclosed and not reasoning)
        or (unclosed and (raw or nout != reasoning))
    ):
        raise SchemaError("Invalid M6 token or timing receipt")


@dataclass(frozen=True)
class PresencePenalty:
    """Subtract once per distinct generated token per answer. Ignore the padded input."""

    width: int
    penalty: float

    def __call__(self, input_ids, scores):
        tokens = input_ids[:, self.width :]
        # All duplicates write the same value computed before any update.
        return scores.scatter_(1, tokens, scores.gather(1, tokens) - self.penalty) if tokens.shape[1] else scores


def generation_options(sampling, width):
    options = dict(sampling)
    penalty = options.pop("presence_penalty", 0)
    if type(penalty) not in (int, float) or not 0 <= penalty <= 2:
        raise SchemaError("Invalid presence penalty")
    return options, [PresencePenalty(width, penalty)] if penalty else []


class Predictor:
    """One checkpoint per process, one generator seed per job, no scenario-aware masks."""

    def __init__(self, suite, seed, temperature, *, sampling=None):
        self.profile = profile = DIAGNOSTIC_PROFILES[suite]
        self.sampling = dict(sampling or {})
        if run_eval.AutoTokenizer is None:
            raise SchemaError("M6 requires the Halo GPU image")
        run_eval.torch.manual_seed(seed)
        self.temperature = temperature
        kwargs = {"revision": profile.revision}
        self.tokenizer = tok = run_eval.AutoTokenizer.from_pretrained(profile.model, **kwargs)
        tok.padding_side = "left"
        self.grammar = Grammar(tok)
        self.think_end = None
        if profile.thinking:
            tokens = tok("</think>", add_special_tokens=False)["input_ids"]
            if len(tokens) != 1 or tok.decode(tokens) != "</think>":
                raise SchemaError("Missing atomic thinking delimiter")
            self.think_end = tokens[0]
        self.model = run_eval._load_model_for_eval(
            profile.model, dtype_val=run_eval.torch.bfloat16, tok_kwargs=kwargs, base_load_kwargs=kwargs, device="cuda"
        ).eval()
        self.eos = run_eval._collect_eos_ids(tok, self.model)
        if not self.eos or self.think_end in self.eos or tok.pad_token_id is None:
            raise SchemaError("Incompatible stop tokens")

    def chat_completion(self, request, *, arm):
        """One already-rendered Mindcraft proxy request on a worker with a fixed decoder."""
        if request.get("model") != self.profile.model or any(k in request for k in ("tools", "functions")):
            raise SchemaError("Expected the pinned M6 model and JSON protocol")
        if (
            request.get("chat_template_kwargs", {}).get("enable_thinking", self.profile.thinking)
            != self.profile.thinking
        ):
            raise SchemaError("Conflicting thinking setting")
        if (
            request.get("temperature", self.temperature) != self.temperature
            or request.get("max_tokens", ANSWER_LIMIT) < ANSWER_LIMIT
            or any(request.get(k, v) != v for k, v in getattr(self, "sampling", {}).items())
            or request.get("presence_penalty", 0) != getattr(self, "sampling", {}).get("presence_penalty", 0)
        ):
            raise SchemaError("Incompatible live generation options")
        raw, nin, nout, reasoning, unclosed, _ = self(arm, [request["messages"]])[0]
        return {
            "model": self.profile.model,
            "choices": [
                {
                    "message": {"role": "assistant", "content": raw},
                    "finish_reason": "length" if unclosed or nout - reasoning == ANSWER_LIMIT else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": nin,
                "completion_tokens": nout,
                "completion_tokens_details": {"reasoning_tokens": reasoning},
            },
            "revision": self.profile.revision,
            "decoder": arm,
            "thinking": self.profile.thinking,
        }

    def __call__(self, arm, batch):
        if arm not in ARMS:
            raise SchemaError("Unknown M6 decoder")
        started = time.monotonic_ns()
        tok = self.tokenizer
        texts = [self.profile.render(tok, m) for m in batch]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False, return_token_type_ids=False)
        sizes = enc["attention_mask"].sum(-1).tolist()
        width = enc["input_ids"].shape[1]
        think = THINK_LIMIT if self.profile.thinking else 0
        if width + ANSWER_LIMIT + think > qm.TOKEN_LIMIT:
            raise SchemaError("Diagnostic exceeds model input budget")
        processor = ActionProcessor(
            self.grammar if arm == "typed" else None,
            width,
            len(batch),
            self.eos[0],
            ANSWER_LIMIT,
            self.think_end,
            think,
        )
        options, processors = generation_options(self.sampling, width)
        cfg = run_eval.GenerationConfig(
            max_new_tokens=ANSWER_LIMIT + think,
            do_sample=True,
            num_beams=1,
            temperature=self.temperature,
            pad_token_id=tok.pad_token_id,
            eos_token_id=self.eos,
            **options,
        )
        with run_eval.torch.inference_mode():
            output = self.model.generate(
                **enc.to(next(self.model.parameters()).device),
                generation_config=cfg,
                logits_processor=[*processors, processor],
            )
        rows = output[:, width:].tolist()
        elapsed = (time.monotonic_ns() - started) // 1000
        answers = []
        for i, (ids, nin) in enumerate(zip(rows, sizes, strict=True)):
            raw, nout, reasoning, unclosed = split_output(ids, tok, self.eos, self.think_end)
            # Charge the batch once, splitting integer microseconds without rounding loss.
            answers.append((raw, nin, nout, reasoning, unclosed, elapsed // len(rows) + int(i < elapsed % len(rows))))
        return answers
