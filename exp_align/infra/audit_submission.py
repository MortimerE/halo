"""Read-only submission auditor implementing Halo Competition checks A01-A31."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_align.infra._yaml_utils import dump_yaml_dict, load_yaml_dict  # noqa: E402
from exp_align.schemas import (  # noqa: E402
    atomic_write_json,
    emit_final_json,
    is_env_path,
)

MAX_FILE_BYTES: Final = 10_000_000
MAX_HISTORY_BYTES: Final = 100_000_000
ALLOWED_SYMLINKS: Final = frozenset({".claude/skills", ".agents/skills"})
ALLOWED_HARDWARE: Final = frozenset({"H100", "H200", "B200", "B300", "RTX 6000 PRO"})
ALLOWED_PARTNERS: Final = frozenset({"modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"})
_SECRET_PREFIXES: Final = (
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9_]{20,}\b")),
    ("huggingface_tok", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("openai_or_sk", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("private_key_header", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)
_BINARY_EXTS: Final = frozenset({".jar", ".class", ".mca", ".dat", ".tar", ".gz", ".zip"})


def _is_inside_repo(path: Path, repo: Path) -> bool:
    try:
        path.resolve().relative_to(repo.resolve())
        return True
    except ValueError:
        return False


def _git(repo: Path, args: Sequence[str], *, check: bool = True, text: bool = True) -> subprocess.CompletedProcess[Any]:
    env = dict(os.environ)
    env["GIT_OPTIONAL_LOCKS"] = "0"
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=text,
        timeout=15.0,
        check=check,
    )


def _load_patterns_file(path: Path, *, repo: Path) -> list[str]:
    if _is_inside_repo(path, repo):
        raise ValueError(f"Refusing pattern file inside checkout: {path}")
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        lines.append(stripped)
    return lines


def _compare_manifest_types(actual: Any, template: Any, prefix: str = "") -> list[str]:
    """Compare recursive keys and exact Python types between actual and template manifests (A12/A13)."""
    errs: list[str] = []
    if isinstance(template, dict):
        if not isinstance(actual, dict):
            return [f"{prefix or 'root'}: expected mapping"]
        if prefix == "extra":
            for ek, ev in actual.items():
                if not isinstance(ev, str):
                    errs.append(f"extra.{ek}: expected string, got {type(ev).__name__}")
            return errs
        if set(actual.keys()) != set(template.keys()):
            missing = sorted(set(template.keys()) - set(actual.keys()))
            extra = sorted(set(actual.keys()) - set(template.keys()))
            if missing:
                errs.append(f"{prefix}: missing keys {missing}")
            if extra:
                errs.append(f"{prefix}: unknown keys {extra}")
            return errs
        for k in template:
            sub_p = f"{prefix}.{k}" if prefix else str(k)
            errs.extend(_compare_manifest_types(actual[k], template[k], sub_p))
        return errs

    if isinstance(template, list):
        if not isinstance(actual, list):
            return [f"{prefix}: expected list, got {type(actual).__name__}"]
        return errs

    if template is None:
        if actual is None:
            return errs
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return [f"{prefix}: expected null or number, got {type(actual).__name__}"]
        return errs

    if isinstance(template, bool):
        if not isinstance(actual, bool):
            return [f"{prefix}: expected bool, got {type(actual).__name__}"]
        return errs

    if isinstance(template, int):
        if isinstance(actual, bool) or not isinstance(actual, int):
            return [f"{prefix}: expected int, got {type(actual).__name__}"]
        return errs

    if isinstance(template, str):
        if not isinstance(actual, str):
            return [f"{prefix}: expected str, got {type(actual).__name__}"]
        return errs

    return errs


def run_audit(
    *,
    repo: Path,
    template_ref: str = "refs/remotes/halo/competition",
    ip_terms_file: Path,
    injection_patterns_file: Path,
    writeup_file: Path | None = None,
    trajectories_dir: Path | None = None,
    trajectories_archive: Path | None = None,
    trufflehog_clean: bool = False,
    history: bool = False,
    final: bool = False,
) -> dict[str, Any]:
    """Run all A01-A31 read-only audit checks and return structured report."""
    t0 = time.monotonic()
    ip_terms = _load_patterns_file(ip_terms_file, repo=repo)
    inj_patterns = [(idx, re.compile(pat, re.IGNORECASE)) for idx, pat in enumerate(_load_patterns_file(injection_patterns_file, repo=repo))]
    ip_regexes = [(idx, re.compile(r"\s+".join(re.escape(w) for w in term.split()), re.IGNORECASE)) for idx, term in enumerate(ip_terms)]

    checks: list[dict[str, Any]] = []

    def _add(cid: str, severity: str, ok: bool, detail: str) -> None:
        eff_sev = "error" if (severity == "F" and final) else ("warn" if severity in {"W", "F"} else "error")
        checks.append({"id": cid, "severity": eff_sev, "ok": ok, "detail": detail})

    head_sha = _git(repo, ["rev-parse", "HEAD"]).stdout.strip()
    tmpl_sha = _git(repo, ["rev-parse", template_ref]).stdout.strip()

    # Tracked files via ls-files -s -z
    ls_raw = _git(repo, ["ls-files", "-s", "-z"], text=False).stdout
    tracked_entries: list[tuple[str, str]] = []
    for chunk in ls_raw.split(b"\x00"):
        if not chunk:
            continue
        meta_b, path_b = chunk.split(b"\t", 1)
        mode = meta_b.decode("utf-8", errors="replace").split()[0]
        tracked_entries.append((mode, path_b.decode("utf-8", errors="surrogateescape")))

    # A01 & A06 & A03 & A04 & A05
    over_10mb: list[str] = []
    bad_bins: list[str] = []
    env_candidates: list[str] = []
    bad_symlinks: list[str] = []
    bad_submod: list[str] = []
    for mode, rel in tracked_entries:
        p = repo / rel
        if mode == "120000" and rel not in ALLOWED_SYMLINKS:
            bad_symlinks.append(rel)
        if mode == "160000" or rel == ".gitmodules":
            bad_submod.append(rel)
        if is_env_path(Path(rel)) and rel != ".env.example":
            env_candidates.append(rel)
            continue
        if p.is_file() and not p.is_symlink():
            if p.suffix.lower() == ".jar":
                bad_bins.append(rel)
            sz = p.stat().st_size
            if sz > MAX_FILE_BYTES:
                over_10mb.append(f"{rel} ({sz})")

    nested_gits = [str(p.relative_to(repo)) for p in repo.rglob(".git") if p != (repo / ".git")]
    _add("A01", "E", not over_10mb and not bad_bins, f"oversize={over_10mb}, jars={bad_bins}" if (over_10mb or bad_bins) else "ok")
    _add("A03", "E", not bad_symlinks, f"disallowed symlinks: {bad_symlinks}" if bad_symlinks else "ok")
    _add("A04", "E", not bad_submod, f"submodules: {bad_submod}" if bad_submod else "ok")
    _add("A05", "E", not nested_gits, f"nested .git: {nested_gits}" if nested_gits else "ok")

    manifest_path = repo / "competition" / "submission.yaml"
    manifest: dict[str, Any] = {}
    manifest_ok = False
    base_commit = ""
    try:
        manifest = load_yaml_dict(manifest_path.read_text(encoding="utf-8"))
        manifest_ok = manifest.get("schema") == 1
        base_commit = str(manifest.get("base_commit", ""))
    except Exception as exc:  # noqa: BLE001
        _add("A11", "E", False, f"manifest parse error: {exc}")
    else:
        _add("A11", "E", manifest_ok, "ok" if manifest_ok else "schema != 1")

    # A10 base_commit checks
    base_ok = bool(re.fullmatch(r"[0-9a-f]{40}", base_commit))
    if base_ok:
        r1 = _git(repo, ["merge-base", "--is-ancestor", base_commit, tmpl_sha], check=False)
        r2 = _git(repo, ["merge-base", "--is-ancestor", base_commit, "HEAD"], check=False)
        base_ok = (r1.returncode == 0) and (r2.returncode == 0)
    _add("A10", "E", base_ok, "ok" if base_ok else f"invalid/non-ancestor base_commit={base_commit!r}")

    base_tracked: set[str] = set()
    if base_ok:
        bt_raw = _git(repo, ["ls-tree", "-r", "--name-only", "-z", base_commit], text=False, check=False).stdout
        for b in bt_raw.split(b"\x00"):
            if b:
                base_tracked.add(b.decode("utf-8", errors="surrogateescape"))
    env_tracked = [rel for rel in env_candidates if rel not in base_tracked]
    _add("A06", "E", not env_tracked, f"tracked env files: {env_tracked}" if env_tracked else "ok")

    # Changed files list (committed + unstaged/staged working-tree edits)
    changed_paths: list[str] = []
    if base_ok:
        for diff_args in (["diff", "--name-only", "-z", f"{base_commit}..HEAD"], ["diff", "--name-only", "-z", base_commit]):
            diff_raw = _git(repo, diff_args, text=False, check=False).stdout
            for b in diff_raw.split(b"\x00"):
                if b:
                    rel = b.decode("utf-8", errors="surrogateescape")
                    if rel not in changed_paths:
                        changed_paths.append(rel)
    untracked_raw = _git(repo, ["ls-files", "--others", "--exclude-standard", "-z"], text=False, check=False).stdout
    for b in untracked_raw.split(b"\x00"):
        if b:
            rel = b.decode("utf-8", errors="surrogateescape")
            if rel not in changed_paths:
                changed_paths.append(rel)

    # A02 blob size sum in base_commit..HEAD
    total_blob_bytes = 0
    if base_ok:
        rev_objs = _git(repo, ["rev-list", "--objects", f"{base_commit}..HEAD"], check=False).stdout
        shas = [ln.split()[0] for ln in rev_objs.splitlines() if ln.strip()]
        if shas:
            proc = subprocess.run(
                ["git", "cat-file", "--batch-check=%(objecttype) %(objectsize)"],
                cwd=str(repo),
                input="\n".join(shas) + "\n",
                capture_output=True,
                text=True,
                check=False,
            )
            for bl in proc.stdout.splitlines():
                parts = bl.split()
                if len(parts) == 2 and parts[0] == "blob":
                    total_blob_bytes += int(parts[1])
    _add("A02", "E", total_blob_bytes < MAX_HISTORY_BYTES, f"bytes={total_blob_bytes}")

    # Content scans A07, A08, A09
    ip_hits: list[str] = []
    inj_hits: list[str] = []
    sec_hits: list[str] = []

    def _scan_text(label_path: str, txt: str) -> None:
        for lno, line in enumerate(txt.splitlines(), start=1):
            for idx, rgx in ip_regexes:
                if rgx.search(line):
                    ip_hits.append(f"{label_path}:{lno} [ip_term#{idx}]")
            for idx, rgx in inj_patterns:
                if rgx.search(line):
                    inj_hits.append(f"{label_path}:{lno} [inj_pattern#{idx}]")
            for sname, srgx in _SECRET_PREFIXES:
                if srgx.search(line):
                    sec_hits.append(f"{label_path}:{lno} [{sname}]")

    tmpl_sub_lines: set[str] = set()
    if base_ok:
        tmpl_sub_lines = set(
            _git(repo, ["show", f"{template_ref}:competition/submission.yaml"], check=False).stdout.splitlines()
        )

    for rel in changed_paths:
        p = repo / rel
        if is_env_path(Path(rel)) or not p.is_file() or p.is_symlink() or p.stat().st_size > MAX_FILE_BYTES:
            continue
        raw_b = p.read_bytes()
        if b"\x00" in raw_b[:8192]:
            continue
        txt = raw_b.decode("utf-8", errors="replace")
        if rel == "competition/submission.yaml" and tmpl_sub_lines:
            filtered = "\n".join("" if ln in tmpl_sub_lines else ln for ln in txt.splitlines())
            _scan_text(rel, filtered)
        else:
            _scan_text(rel, txt)

    if history and base_ok:
        rev_objs = _git(repo, ["rev-list", "--objects", f"{base_commit}..HEAD"], check=False).stdout
        for ln in rev_objs.splitlines():
            parts = ln.split(maxsplit=1)
            if len(parts) == 2:
                sha, rpath = parts
                raw_b = _git(repo, ["cat-file", "blob", sha], text=False, check=False).stdout
                if len(raw_b) <= MAX_FILE_BYTES and b"\x00" not in raw_b[:8192]:
                    txt = raw_b.decode("utf-8", errors="replace")
                    if rpath == "competition/submission.yaml" and tmpl_sub_lines:
                        txt = "\n".join("" if line in tmpl_sub_lines else line for line in txt.splitlines())
                    _scan_text(f"history:{rpath}", txt)

    _add("A07", "E", not ip_hits, f"hits={ip_hits}" if ip_hits else "ok")
    _add("A08", "E", not inj_hits, f"hits={inj_hits}" if inj_hits else "ok")
    _add("A09", "W", not sec_hits, f"hits={sec_hits}" if sec_hits else "ok")

    # A12 & A13 vs template manifest
    tmpl_raw = _git(repo, ["show", f"{template_ref}:competition/submission.yaml"], check=False).stdout
    if tmpl_raw.strip() and manifest:
        tmpl_data = load_yaml_dict(tmpl_raw)
        diff_type_errs = _compare_manifest_types(manifest, tmpl_data)
        key_errs = [e for e in diff_type_errs if "missing keys" in e or "unknown keys" in e]
        type_errs = [e for e in diff_type_errs if e not in key_errs]
        _add("A12", "E", not key_errs, "; ".join(key_errs) if key_errs else "ok")
        _add("A13", "E", not type_errs, "; ".join(type_errs) if type_errs else "ok")
    else:
        _add("A12", "E", False, "could not load template manifest")
        _add("A13", "E", False, "could not load template manifest")

    # A14-A20, A22-A31
    track = str(manifest.get("track", ""))
    extra = manifest.get("extra") if isinstance(manifest.get("extra"), dict) else {}
    _add(
        "A14",
        "E",
        bool(re.fullmatch(r"(opt|ft)-(gpt-oss|gemma|mistral|inkling|meta|nemotron|hf)", track))
        and bool(manifest.get("title"))
        and bool(manifest.get("description"))
        and bool(extra.get("model")),
        "ok" if (track and manifest.get("title") and manifest.get("description") and extra.get("model")) else "unfilled track/title/description/extra.model",
    )

    run_sec = manifest.get("run") if isinstance(manifest.get("run"), dict) else {}
    rcmd = str(run_sec.get("command", ""))
    rgpus = run_sec.get("gpus")
    rmin = run_sec.get("minutes")
    rcfg = str(run_sec.get("config", ""))
    tracked_set = {rel for _, rel in tracked_entries}
    a15_ok = (
        rcmd.startswith(("python ", "bash ", "halo ", "torchrun "))
        and "--report_to=none" in rcmd
        and all(bad not in rcmd for bad in ("pip install", "uv pip", "uv sync"))
        and (isinstance(rgpus, int) and not isinstance(rgpus, bool) and 1 <= rgpus <= 8)
        and str(run_sec.get("hardware", "")) in ALLOWED_HARDWARE
        and (isinstance(rmin, (int, float)) and not isinstance(rmin, bool) and rmin > 0)
        and (not rcfg or rcfg in tracked_set)
    )
    _add("A15", "E", a15_ok, "ok" if a15_ok else "incomplete/invalid run block")

    a16_ok = (
        base_ok
        and _git(repo, ["diff", "--quiet", base_commit, "--", "pyproject.toml", "uv.lock"], check=False).returncode == 0
    )
    _add("A16", "E", a16_ok, "ok" if a16_ok else "pyproject.toml or uv.lock modified")

    res_sec = manifest.get("result") if isinstance(manifest.get("result"), dict) else {}
    pts = res_sec.get("points") if isinstance(res_sec.get("points"), list) else []
    a17_ok = (
        bool(res_sec.get("metric"))
        and bool(res_sec.get("unit"))
        and bool(res_sec.get("conditions"))
        and isinstance(res_sec.get("baseline"), (int, float))
        and not isinstance(res_sec.get("baseline"), bool)
        and isinstance(res_sec.get("value"), (int, float))
        and not isinstance(res_sec.get("value"), bool)
        and isinstance(res_sec.get("repeats"), int)
        and not isinstance(res_sec.get("repeats"), bool)
        and res_sec.get("repeats", 0) >= 3
        and isinstance(res_sec.get("seed"), int)
        and not isinstance(res_sec.get("seed"), bool)
        and all(
            isinstance(pt, dict)
            and set(pt.keys()) == {"label", "baseline", "value"}
            and isinstance(pt["label"], str)
            for pt in pts
        )
    )
    _add("A17", "E", a17_ok, "ok" if a17_ok else "unfilled/invalid result metrics")

    ft_sec = manifest.get("finetune") if isinstance(manifest.get("finetune"), dict) else {}
    if track.startswith("ft-"):
        gwith = ft_sec.get("generated_with") if isinstance(ft_sec.get("generated_with"), list) else []
        ecmd = str(ft_sec.get("eval_command", ""))
        rec_p = str(ft_sec.get("recipe", ""))
        dc_p = str(ft_sec.get("dataset_code", ""))
        a18_ok = (
            bool(ft_sec.get("checkpoint"))
            and bool(ft_sec.get("dataset"))
            and bool(ft_sec.get("eval_data"))
            and bool(ft_sec.get("command"))
            and (rec_p in tracked_set)
            and (dc_p in tracked_set)
            and bool(gwith)
            and all(isinstance(x, str) and ": " in x for x in gwith)
            and (ecmd.startswith("python ") or ecmd.startswith("bash "))
            and "--report_to=none" in ecmd
        )
        _add("A18", "E", a18_ok, "ok" if a18_ok else "incomplete finetune section")
        a19_ok = False
        if rec_p and (repo / rec_p).is_file():
            try:
                rcfg_yaml = load_yaml_dict((repo / rec_p).read_text(encoding="utf-8"))
                a19_ok = (rcfg_yaml.get("seed") == res_sec.get("seed")) and (rec_p in str(ft_sec.get("command", "")))
            except Exception:  # noqa: BLE001
                a19_ok = False
        _add("A19", "E", a19_ok, "ok" if a19_ok else "recipe seed or command mismatch")
    else:
        _add("A18", "W", True, "skipped (not ft-* track)")
        _add("A19", "W", True, "skipped (not ft-* track)")

    pt_list = manifest.get("partner_tracks") if isinstance(manifest.get("partner_tracks"), list) else []
    partner_sec = manifest.get("partner") if isinstance(manifest.get("partner"), dict) else {}
    p_used = str(partner_sec.get("used", ""))
    a20_ok = all(p in ALLOWED_PARTNERS for p in pt_list) and (not pt_list or (bool(p_used) and all(p in p_used for p in pt_list)))
    _add("A20", "E", a20_ok, "ok" if a20_ok else "partner_tracks invalid or missing from partner.used")

    if writeup_file is not None and writeup_file.is_file():
        wtxt = writeup_file.read_text(encoding="utf-8").lower()
        a21_ok = all(p in wtxt for p in pt_list) and all(p in p_used.lower() for p in pt_list)
        _add("A21", "E", a21_ok, "ok" if a21_ok else "writeup/partner disclosure parity mismatch")
    else:
        _add("A21", "F", False, "unchecked (--writeup-file not supplied)")

    sub_md = repo / "competition" / "SUBMISSION.md"
    sub_txt = sub_md.read_text(encoding="utf-8") if sub_md.is_file() else ""
    req_headings = ("## Track", "## What changed and why", "## Result", "## How to reproduce", "## What it builds on", "## Limits", "## Acknowledgment")
    ack_lines = [ln.strip() for ln in sub_txt.splitlines() if ln.strip().startswith("- Rules read and accepted by:")]
    ack_ok = bool(ack_lines) and "<!--" not in ack_lines[0] and len(ack_lines[0]) > len("- Rules read and accepted by:")
    a22_ok = (
        all(h in sub_txt for h in req_headings)
        and f"- Track: {track}" in sub_txt
        and f"- Model: {extra.get('model', '')}" in sub_txt
        and ack_ok
    )
    _add("A22", "E", a22_ok, "ok" if a22_ok else "SUBMISSION.md fields/headings mismatch")
    _add("A23", "W", len(sub_txt.splitlines()) <= 60, f"lines={len(sub_txt.splitlines())}")

    fin_ok = (
        manifest.get("final_review") is True
        and bool(re.match(r"^https://", str(manifest.get("writeup", ""))))
        and (not track.startswith("ft-") or bool(re.match(r"^https://x\.com/[^/]+/status/[0-9]+$", str(ft_sec.get("post", "")))))
    )
    _add("A24", "F", fin_ok, "ok" if fin_ok else "final_review/writeup/post pending")

    traj_list = manifest.get("trajectories") if isinstance(manifest.get("trajectories"), list) else []
    a25_ok = all(
        (isinstance(t, str) and (t.startswith("https://huggingface.co/") or (t in tracked_set and (repo / t).stat().st_size <= MAX_FILE_BYTES)))
        for t in traj_list
    )
    _add("A25", "E", a25_ok, "ok" if a25_ok else "invalid trajectory reference")

    a26_ok = bool(trufflehog_clean and trajectories_archive and trajectories_archive.is_file())
    _add("A26", "F", a26_ok, "ok" if a26_ok else "Run: docker run --rm -v \"$PWD:/pwd\" trufflesecurity/trufflehog:latest filesystem /pwd/trajectories")

    art_list = manifest.get("artifacts") if isinstance(manifest.get("artifacts"), list) else []
    _add("A27", "E", all(isinstance(a, str) and a in tracked_set for a in art_list), "ok" if all(a in tracked_set for a in art_list) else "untracked artifact paths")

    agents_list = manifest.get("agents") if isinstance(manifest.get("agents"), list) else []
    _add("A28", "W", bool(agents_list) and isinstance(manifest.get("builds_on"), list), "ok" if agents_list else "agents list empty")

    branches_r = _git(repo, ["branch", "-r"], check=False).stdout.splitlines()
    authors = set(_git(repo, ["log", "--format=%ae", f"{base_commit}..HEAD"], check=False).stdout.splitlines()) if base_ok else set()
    _add("A29", "W", len(branches_r) <= 50 and len(authors) <= 4, f"remote_branches={len(branches_r)}, authors={len(authors)}")

    dirty = bool(_git(repo, ["status", "--porcelain"], check=False).stdout.strip())
    _add("A30", "W", not dirty, "clean" if not dirty else "working tree has uncommitted changes")

    outside = [rel for rel in changed_paths if rel.startswith(("halo/", "scripts/", "tests/", "examples/"))]
    _add("A31", "W", not outside, f"touched core paths: {outside}" if outside else "ok")

    errors = sum(1 for c in checks if not c["ok"] and c["severity"] == "error")
    warnings = sum(1 for c in checks if not c["ok"] and c["severity"] == "warn")
    return {
        "tool": "audit_submission",
        "ok": errors == 0,
        "exit_code": 0 if errors == 0 else 3,
        "wall_sec": round(time.monotonic() - t0, 4),
        "head": head_sha,
        "base_commit": base_commit,
        "template_ref_sha": tmpl_sha,
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    }


def self_test() -> dict[str, Any]:
    """Run T11a §5 audit_submission self-tests on throwaway git fixtures."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        repo = tmp / "fake_repo"
        repo.mkdir()
        ip_f = tmp / "ip.txt"
        inj_f = tmp / "inj.txt"
        ip_f.write_text("SecretCodeName\n", encoding="utf-8")
        inj_f.write_text("synthetic steer test pattern\n", encoding="utf-8")

        _git(repo, ["init", "-b", "competition"])
        _git(repo, ["config", "user.name", "Test User"])
        _git(repo, ["config", "user.email", "test@example.com"])

        (repo / "pyproject.toml").write_text("[project]\nname='halo'\n", encoding="utf-8")
        (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
        (repo / "competition").mkdir()
        tmpl = {
            "schema": 1,
            "track": "",
            "partner_tracks": [],
            "title": "",
            "description": "",
            "base_commit": "",
            "run": {"command": "", "config": "", "gpus": 1, "hardware": "", "minutes": None},
            "result": {"metric": "", "unit": "", "baseline": None, "value": None, "repeats": None, "seed": None, "conditions": "", "points": []},
            "finetune": {"checkpoint": "", "recipe": "", "command": "", "dataset": "", "dataset_code": "", "generated_with": [], "eval_command": "", "eval_data": "", "post": ""},
            "partner": {"used": "", "url": "", "video": ""},
            "final_review": False,
            "trajectories": [],
            "builds_on": [],
            "writeup": "",
            "artifacts": [],
            "agents": [],
            "notes": "",
            "limitations": "",
            "extra": {},
        }
        (repo / "competition" / "submission.yaml").write_text(dump_yaml_dict(tmpl), encoding="utf-8")
        (repo / "competition" / "SUBMISSION.md").write_text("# Submission\n", encoding="utf-8")
        _git(repo, ["add", "."])
        _git(repo, ["commit", "-m", "base"])
        base_sha = _git(repo, ["rev-parse", "HEAD"]).stdout.strip()
        _git(repo, ["update-ref", "refs/remotes/halo/competition", base_sha])

        # Clean work commit
        _git(repo, ["checkout", "-b", "work"])
        (repo / "exp_align").mkdir()
        rec_p = repo / "exp_align" / "recipe.yaml"
        rec_p.write_text("seed: 42\n", encoding="utf-8")
        code_p = repo / "exp_align" / "data.py"
        code_p.write_text("# clean\n", encoding="utf-8")

        filled = dict(tmpl)
        filled.update(
            {
                "track": "ft-hf",
                "partner_tracks": ["modal"],
                "title": "Test Title",
                "description": "Test Desc",
                "base_commit": base_sha,
                "run": {"command": "python exp_align/recipe.yaml --report_to=none", "config": "exp_align/recipe.yaml", "gpus": 1, "hardware": "H200", "minutes": 5},
                "result": {"metric": "score", "unit": "pts", "baseline": 10.0, "value": 20.0, "repeats": 3, "seed": 42, "conditions": "greedy", "points": [{"label": "p1", "baseline": 10.0, "value": 20.0}]},
                "finetune": {"checkpoint": "u/ckpt", "recipe": "exp_align/recipe.yaml", "command": "halo launch sft exp_align/recipe.yaml", "dataset": "u/ds", "dataset_code": "exp_align/data.py", "generated_with": ["mistral: m"], "eval_command": "python eval.py --report_to=none", "eval_data": "u/ev", "post": "https://x.com/u/status/1"},
                "partner": {"used": "modal for GPU", "url": "", "video": ""},
                "final_review": True,
                "writeup": "https://hf.co/spaces/u/w",
                "agents": [{"name": "antigravity", "model": "gemini"}],
                "extra": {"model": "Qwen/Qwen3-4B-Instruct-2507"},
            }
        )
        (repo / "competition" / "submission.yaml").write_text(dump_yaml_dict(filled), encoding="utf-8")
        (repo / "competition" / "SUBMISSION.md").write_text(
            "## Track\n- Track: ft-hf\n- Model: Qwen/Qwen3-4B-Instruct-2507\n## What changed and why\nok\n## Result\n20\n## How to reproduce\nok\n## What it builds on\nnone\n## Limits\nnone\n## Acknowledgment\n- Rules read and accepted by: @MortimerE, 2026-12-11\n",
            encoding="utf-8",
        )
        _git(repo, ["add", "."])
        _git(repo, ["commit", "-m", "clean submission"])

        res_clean = run_audit(repo=repo, ip_terms_file=ip_f, injection_patterns_file=inj_f)
        assert res_clean["errors"] == 0, f"Expected 0 errors, got {res_clean['checks']}"

        # Case 9: IP hit mutation detected with path:line and label, without matched literal
        (repo / "exp_align" / "bad.py").write_text("# SecretCodeName leaked here\n", encoding="utf-8")
        res_ip = run_audit(repo=repo, ip_terms_file=ip_f, injection_patterns_file=inj_f)
        a07 = next(c for c in res_ip["checks"] if c["id"] == "A07")
        assert not a07["ok"] and "exp_align/bad.py:1" in a07["detail"] and "SecretCodeName" not in a07["detail"]

        # Case 11: pattern file inside checkout refused
        inside_ip = repo / "inside_ip.txt"
        inside_ip.write_text("x\n", encoding="utf-8")
        try:
            run_audit(repo=repo, ip_terms_file=inside_ip, injection_patterns_file=inj_f)
            raise AssertionError("Expected ValueError for terms file inside repo")
        except ValueError:
            pass

    return {"tool": "audit_submission", "ok": True, "exit_code": 0, "wall_sec": 0.0}


def _main(argv: Sequence[str]) -> int:
    """CLI entry point for audit_submission.py."""
    if sys.version_info < (3, 12):
        sys.stderr.write("Python 3.12 or newer is required.\n")
        return 2
    t0 = time.monotonic()
    if len(argv) == 1 and argv[0] == "self-test":
        res = self_test()
        res["wall_sec"] = round(time.monotonic() - t0, 4)
        emit_final_json(res)
        return 0

    cleaned_argv = [a for a in argv if a != "check"]
    parser = argparse.ArgumentParser(description="Read-only Halo Competition submission auditor (A01-A31).")
    parser.add_argument("--repo", type=Path, default=_REPO_ROOT)
    parser.add_argument("--template-ref", default="refs/remotes/halo/competition")
    parser.add_argument("--ip-terms-file", type=Path, default=_REPO_ROOT.parent / "specs" / "ip_terms.txt")
    parser.add_argument("--injection-patterns-file", type=Path, default=_REPO_ROOT.parent / "specs" / "injection_patterns.txt")
    parser.add_argument("--writeup-file", type=Path)
    parser.add_argument("--trajectories-dir", type=Path)
    parser.add_argument("--trajectories-archive", type=Path)
    parser.add_argument("--trufflehog-clean", action="store_true")
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(cleaned_argv)

    try:
        res = run_audit(
            repo=args.repo,
            template_ref=args.template_ref,
            ip_terms_file=args.ip_terms_file,
            injection_patterns_file=args.injection_patterns_file,
            writeup_file=args.writeup_file,
            trajectories_dir=args.trajectories_dir,
            trajectories_archive=args.trajectories_archive,
            trufflehog_clean=args.trufflehog_clean,
            history=args.history,
            final=args.final,
        )
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"Audit usage/input error: {exc}\n")
        return 2
    res["wall_sec"] = round(time.monotonic() - t0, 4)
    if args.json_out is not None:
        atomic_write_json(args.json_out, res)
    emit_final_json(res)
    return int(res["exit_code"])


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
