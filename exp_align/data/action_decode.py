"""State-independent typed JSON decoding for the Halo Minecraft action protocol."""

from __future__ import annotations

import json
import re

from exp_align.data import mechanics_arms
from exp_align.environments.minecraft import action_contract as ac
from exp_align.schemas import SchemaError


class Grammar:
    """Compile once per tokenizer. Never read scenario options, inventory or targets."""

    def __init__(self, tokenizer):
        def encode(text):
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            if not ids or tokenizer.decode(ids) != text:
                raise SchemaError("Action decoder literal failed tokenizer round trip")
            return tuple(ids)

        self._headers = []
        for prefix in mechanics_arms.headers():
            header = json.loads(prefix.partition(', "item_or_blueprint":')[0] + "}")
            self._headers.append((header["action_type"], header["target_player"], encode(prefix)))
        self.configure_skills(ac.SKILLS, ac.TRADE_NPCS)
        # Qwen byte-level BPE. Leave all public IDs and coordinates available,
        # including namespaced and spaced forms. Speech after the delimiter is free.
        vocab = tokenizer.get_vocab()
        self.first = tuple(i for t, i in vocab.items() if re.fullmatch(r"[a-zA-Z0-9_:.+-]+", t))
        rest = tuple(i for t, i in vocab.items() if re.fullmatch(r"[a-zA-Z0-9_:.+Ġ -]+", t))
        self.amount = encode('", "amount": ')
        self.message = encode(', "message": "')
        self.zero = encode("0")
        self.digits = tuple(encode(str(d))[0] for d in range(10))
        if any(len(encode(str(d))) != 1 for d in range(10)) or not self.first:
            raise SchemaError("Expected Qwen digit and identifier tokens")
        self.more = (*rest, self.amount[0])
        self.number = (*self.digits, self.message[0])
        self.indices = {}

    def configure_skills(self, skills, trade_targets):
        """Bind a worker to its fixed dispatcher once, independently of any decision or scenario."""
        if not skills or not set(skills) <= ac.SKILLS.keys() or not set(trade_targets) <= set(ac.TRADE_NPCS):
            raise SchemaError("Unknown worker capability")
        if "trade" in skills and not trade_targets:
            raise SchemaError("Trade requires a supported NPC type")
        self.root = {}
        for skill, target, tokens in self._headers:
            if skill not in skills or (skill == "trade" and target not in trade_targets):
                continue
            node = self.root
            for token in tokens:
                node = node.setdefault(token, {})
            node[None] = skill

    def index(self, input_ids, tokens):
        # Reuse the large identifier masks across calls. Small transitions are
        # immutable tuples shared across all rows in a batch.
        key = (input_ids.device, id(tokens))
        if key not in self.indices:
            self.indices[key] = (tokens, input_ids.new_tensor(tokens))
        return self.indices[key][1]


class Cursor:
    def __init__(self, grammar):
        self.g = grammar
        self.node = grammar.root
        self.state = "header"
        self.forced = ()
        self.skill = None

    def allowed(self):
        if self.forced:
            return self.forced[:1]
        if self.state == "header":
            return tuple(self.node)
        if self.state == "first":
            return self.g.first
        if self.state == "more":
            return self.g.more
        if self.state == "positive":
            return self.g.digits[1:]
        if self.state == "number":
            return self.g.number
        return None

    def advance(self, token):
        if self.forced:
            self.forced = self.forced[1:]
        elif self.state == "header":
            self.node = self.node[token]
            if None in self.node:
                self.skill = self.node[None]
                self.state = "first" if ac.ITEM in ac.SKILLS[self.skill].required else "free"
        elif self.state == "first":
            self.state = "more"
        elif self.state == "more" and token == self.g.amount[0]:
            self.forced = self.g.amount[1:]
            if ac.COUNT not in ac.SKILLS[self.skill].required:
                self.forced += self.g.zero + self.g.message
                self.state = "free"
            elif self.skill in ("consume", "equip"):
                self.forced += (self.g.digits[1], *self.g.message)
                self.state = "free"
            else:
                self.state = "positive"
        elif self.state == "positive":
            self.state = "number"
        elif self.state == "number" and token == self.g.message[0]:
            self.forced = self.g.message[1:]
            self.state = "free"


class ActionProcessor:
    """Hugging Face logits processor. Mask only final actions, never reasoning."""

    def __init__(self, grammar, width, rows, eos, answer_limit, think_end=None, think_limit=0):
        self.width = width
        self.eos = (eos,)
        self.limit = answer_limit
        self.think_end = think_end
        self.think_limit = think_limit
        self.starts = [None if think_end is not None else 0] * rows
        self.cursors = [Cursor(grammar) if grammar else None for _ in range(rows)]

    def __call__(self, input_ids, scores):
        n = input_ids.shape[1] - self.width
        if len(scores) != len(self.starts):
            raise SchemaError("Unsupported beam or batch expansion")
        last = input_ids[:, -1].tolist() if n else [None] * len(scores)
        for i, token in enumerate(last):
            cursor = self.cursors[i]
            if self.starts[i] is None and token == self.think_end:
                self.starts[i] = n
            start = self.starts[i]
            if start is None:
                allowed = self.eos if n >= self.think_limit else None
            elif n - start >= self.limit:
                allowed = self.eos
            elif cursor:
                if n > start:
                    cursor.advance(token)
                allowed = cursor.allowed()
            else:
                allowed = None
            if allowed is not None:
                allowed = cursor.g.index(input_ids, allowed) if len(allowed) > 64 else list(allowed)
                values = scores[i, allowed]
                scores[i].fill_(float("-inf"))
                scores[i, allowed] = values
        return scores
