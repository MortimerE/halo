"""Pure-Python YAML subset loader/dumper with optional PyYAML acceleration."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

try:
    import yaml  # type: ignore[import-not-found]
except ImportError:
    yaml = None


def _strip_yaml_comment(line: str) -> str:
    """Strip unquoted YAML comment suffix cleanly."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _split_top_level_commas(text: str) -> list[str]:
    """Split comma-separated items while respecting quotes and nested brackets/braces."""
    parts: list[str] = []
    cur: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    depth_square = 0
    depth_curly = 0
    for ch in text:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            cur.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            cur.append(ch)
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            cur.append(ch)
            continue
        if not in_single and not in_double:
            if ch == "[":
                depth_square += 1
            elif ch == "]" and depth_square > 0:
                depth_square -= 1
            elif ch == "{":
                depth_curly += 1
            elif ch == "}" and depth_curly > 0:
                depth_curly -= 1
            elif ch == "," and depth_square == 0 and depth_curly == 0:
                parts.append("".join(cur))
                cur = []
                continue
        cur.append(ch)
    if cur or parts:
        parts.append("".join(cur))
    return parts


def _split_top_level_colon(text: str) -> tuple[str, str]:
    """Split a mapping entry on the first unquoted colon."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            return text[:idx], text[idx + 1 :]
    raise ValueError(f"Unsupported inline YAML mapping entry: {text!r}")


def _parse_yaml_scalar(raw: str) -> Any:
    """Parse a YAML scalar or inline JSON-style value without PyYAML."""
    val = raw.strip()
    if not val or val in {"null", "Null", "NULL", "~"}:
        return None
    if val in {"true", "True", "TRUE"}:
        return True
    if val in {"false", "False", "FALSE"}:
        return False
    if val.startswith('"') and val.endswith('"') and len(val) >= 2:
        return bytes(val[1:-1], "utf-8").decode("unicode_escape")
    if val.startswith("'") and val.endswith("'") and len(val) >= 2:
        return val[1:-1].replace("''", "'")
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        return [] if not inner else [_parse_yaml_scalar(item) for item in _split_top_level_commas(inner)]
    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for part in _split_top_level_commas(inner):
            k, v = _split_top_level_colon(part)
            out[k.strip()] = _parse_yaml_scalar(v)
        return out
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _fallback_yaml_load(text: str) -> dict[str, Any]:
    """Minimal deterministic YAML subset parser for flat/nested mappings and lists."""
    tokens: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.lstrip(" ")))

    def parse_block(idx: int, base_indent: int) -> tuple[Any, int]:
        if idx >= len(tokens):
            return {}, idx
        indent, content = tokens[idx]
        if content.startswith("- "):
            items: list[Any] = []
            while idx < len(tokens):
                ind, txt = tokens[idx]
                if ind < base_indent or not txt.startswith("- "):
                    break
                item_raw = txt[2:].strip()
                if ":" in item_raw and not item_raw.startswith(('"', "'", "{", "[")):
                    first_k, first_v = item_raw.split(":", 1)
                    obj: dict[str, Any] = {first_k.strip(): _parse_yaml_scalar(first_v)}
                    idx += 1
                    item_indent = ind + 2
                    while idx < len(tokens) and tokens[idx][0] >= item_indent and not tokens[idx][1].startswith("- "):
                        sub_ind, sub_txt = tokens[idx]
                        if ":" not in sub_txt:
                            raise ValueError(f"Unsupported YAML line in list item: {sub_txt!r}")
                        sk, sv = sub_txt.split(":", 1)
                        if sv.strip():
                            obj[sk.strip()] = _parse_yaml_scalar(sv)
                            idx += 1
                        else:
                            nested, idx = parse_block(idx + 1, sub_ind + 2)
                            obj[sk.strip()] = nested
                    items.append(obj)
                else:
                    items.append(_parse_yaml_scalar(item_raw))
                    idx += 1
            return items, idx

        mapping: dict[str, Any] = {}
        while idx < len(tokens):
            ind, txt = tokens[idx]
            if ind < base_indent or txt.startswith("- "):
                break
            if ":" not in txt:
                raise ValueError(f"Unsupported YAML mapping line: {txt!r}")
            key, val_raw = txt.split(":", 1)
            key = key.strip()
            if val_raw.strip():
                mapping[key] = _parse_yaml_scalar(val_raw)
                idx += 1
            else:
                idx += 1
                if idx < len(tokens) and tokens[idx][0] > ind:
                    nested, idx = parse_block(idx, tokens[idx][0])
                    mapping[key] = nested
                else:
                    mapping[key] = {}
        return mapping, idx

    parsed, _ = parse_block(0, tokens[0][0] if tokens else 0)
    if not isinstance(parsed, dict):
        raise ValueError("Top-level YAML must be a mapping")
    return parsed


def _format_yaml_scalar(val: Any) -> str:
    """Format scalar YAML value cleanly."""
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    s = str(val)
    return json.dumps(s)


def _fallback_yaml_dump(obj: Mapping[str, Any], indent: int = 0) -> str:
    """Serialize mapping to clean YAML text without PyYAML."""
    lines: list[str] = []
    pad = " " * indent
    for key, val in obj.items():
        if isinstance(val, Mapping):
            if not val:
                lines.append(f"{pad}{key}: {{}}")
            else:
                lines.append(f"{pad}{key}:")
                lines.append(_fallback_yaml_dump(val, indent + 2).rstrip("\n"))
        elif isinstance(val, list):
            if not val:
                lines.append(f"{pad}{key}: []")
            else:
                lines.append(f"{pad}{key}:")
                for item in val:
                    if isinstance(item, Mapping):
                        items_kv = list(item.items())
                        first_k, first_v = items_kv[0]
                        lines.append(f"{pad}  - {first_k}: {_format_yaml_scalar(first_v)}")
                        for sk, sv in items_kv[1:]:
                            lines.append(f"{pad}    {sk}: {_format_yaml_scalar(sv)}")
                    else:
                        lines.append(f"{pad}  - {_format_yaml_scalar(item)}")
        else:
            lines.append(f"{pad}{key}: {_format_yaml_scalar(val)}")
    return "\n".join(lines) + "\n"


def load_yaml_dict(text: str) -> dict[str, Any]:
    """Parse YAML text into a dictionary using PyYAML or stdlib fallback."""
    if yaml is not None:
        data = yaml.safe_load(text)
    else:
        data = _fallback_yaml_load(text)
    if not isinstance(data, dict):
        raise ValueError("YAML config top-level must be a mapping")
    return data


def dump_yaml_dict(data: Mapping[str, Any]) -> str:
    """Dump dictionary to YAML string using PyYAML or stdlib fallback."""
    if yaml is not None:
        return str(yaml.safe_dump(dict(data), sort_keys=False))
    return _fallback_yaml_dump(data)
