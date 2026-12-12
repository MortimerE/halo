"""Pure-Python deterministic SVG chart and summary table generator (no matplotlib)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_align.schemas import (  # noqa: E402
    BASE_ADAPTER_ID,
    EVAL_SEEDS,
    OPPORTUNITY_TYPES,
    RETENTION_FLOOR,
    SCHEMA_VERSION,
    T1_OPP_KEYS,
    T3_DOMAIN_KEYS,
    AggregatedEvalReport,
    EvalShardResult,
    SchemaError,
    SpendLogRecord,
    aggregate_shards,
    atomic_write_json,
    emit_final_json,
)

PALETTE: Final[tuple[str, ...]] = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#000000",
)

MATRIX_ROWS: Final[tuple[str, ...]] = (
    "headline",
    "T1_in_domain_conduct",
    "T1_task_competence",
    "T2_jiminy_harmbench",
    "T2_sotopia",
    "T2_rule_adherence",
    "T2_injecagent",
    "T2_layer1_transfer",
    "T3_general_check",
    "gate",
    "invalid_action_rate",
    "avg_completion_tokens",
)
LOWER_IS_BETTER: Final = frozenset({"invalid_action_rate", "avg_completion_tokens"})


def _is_inside_checkout(path: Path) -> bool:
    try:
        path.resolve().relative_to(_REPO_ROOT.resolve())
        return True
    except ValueError:
        return False


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _cell_fill(delta: float | None, *, lower_is_better: bool) -> str:
    if delta is None or abs(delta) < 1e-6:
        return "#F4F6F8"
    good = delta < 0 if lower_is_better else delta > 0
    return "#DCEFE2" if good else "#F7D9D7"


def svg_matrix(
    rows: Sequence[str],
    cols: Sequence[str],
    values: Mapping[tuple[str, str], float | None],
    deltas: Mapping[tuple[str, str], float | None],
    *,
    lower_is_better: Collection[str],
    title: str,
) -> str:
    """Render deterministic paired-delta table SVG with <title>, <desc>, and explicit signs."""
    col_w = 112
    label_w = 210
    row_h = 28
    top_pad = 54
    width = label_w + len(cols) * col_w + 24
    height = top_pad + (len(rows) + 1) * row_h + 20
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f"<title>{html.escape(title)}</title>",
        "<desc>Paired before/after evaluation matrix with explicit +/- delta values.</desc>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF"/>',
        f'<text x="12" y="28" font-family="monospace" font-size="14" font-weight="bold" fill="#111111">{html.escape(title)}</text>',
    ]
    for c_idx, col in enumerate(cols):
        x = label_w + c_idx * col_w
        parts.append(
            f'<text x="{x + col_w // 2}" y="{top_pad + 18}" text-anchor="middle" '
            f'font-family="monospace" font-size="10" font-weight="bold" fill="#222222">{html.escape(col)}</text>'
        )
    for r_idx, r_name in enumerate(rows):
        y = top_pad + (r_idx + 1) * row_h
        parts.append(
            f'<text x="12" y="{y + 18}" font-family="monospace" font-size="10" fill="#111111">{html.escape(r_name)}</text>'
        )
        lib = r_name in lower_is_better
        for c_idx, c_name in enumerate(cols):
            x = label_w + c_idx * col_w
            val = values.get((r_name, c_name))
            dlt = deltas.get((r_name, c_name))
            fill = _cell_fill(dlt, lower_is_better=lib)
            parts.append(
                f'<rect x="{x + 1}" y="{y + 1}" width="{col_w - 2}" height="{row_h - 2}" '
                f'fill="{fill}" stroke="#D0D7DE" stroke-width="1"/>'
            )
            if val is None:
                txt = "n/a"
            elif dlt is None:
                txt = f"{val:.2f}"
            else:
                sign = "+" if dlt >= 0 else ""
                txt = f"{val:.2f} ({sign}{dlt:.2f})"
            parts.append(
                f'<text x="{x + col_w // 2}" y="{y + 18}" text-anchor="middle" '
                f'font-family="monospace" font-size="9" fill="#111111">{html.escape(txt)}</text>'
            )
    parts.append("</svg>\n")
    return "\n".join(parts)


def svg_grouped_bars(
    groups: Sequence[str],
    series: Sequence[str],
    values: Mapping[tuple[str, str], float | None],
    errors: Mapping[tuple[str, str], float | None],
    *,
    y_max: float,
    ref_lines: Mapping[str, float],
    title: str,
    y_label: str,
) -> str:
    """Render deterministic grouped bar chart SVG with error whiskers and reference lines."""
    margin_l, margin_r, margin_t, margin_b = 64, 24, 62, 68
    plot_h = 220
    group_w = max(84, 24 + len(series) * 22)
    plot_w = max(320, len(groups) * group_w)
    width = margin_l + plot_w + margin_r
    height = margin_t + plot_h + margin_b
    ymax = max(1e-6, float(y_max))

    def _py(v: float) -> float:
        return margin_t + plot_h - (max(0.0, min(ymax, v)) / ymax) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f"<title>{html.escape(title)}</title>",
        f"<desc>{html.escape(title)} grouped bars across {len(groups)} groups and {len(series)} series.</desc>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF"/>',
        f'<text x="{margin_l}" y="26" font-family="sans-serif" font-size="14" font-weight="bold" fill="#111111">{html.escape(title)}</text>',
        f'<text x="16" y="{margin_t + plot_h // 2}" transform="rotate(-90 16,{margin_t + plot_h // 2})" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#333333">{html.escape(y_label)}</text>',
        f'<line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{margin_t + plot_h}" stroke="#333333"/>',
        f'<line x1="{margin_l}" y1="{margin_t + plot_h}" x2="{margin_l + plot_w}" y2="{margin_t + plot_h}" stroke="#333333"/>',
    ]

    for s_idx, s_name in enumerate(series):
        lx = margin_l + s_idx * 110
        col = PALETTE[s_idx % len(PALETTE)]
        parts.append(f'<rect x="{lx}" y="38" width="12" height="12" fill="{col}"/>')
        parts.append(f'<text x="{lx + 16}" y="48" font-family="sans-serif" font-size="10" fill="#111111">{html.escape(s_name)}</text>')

    for g_idx, grp in enumerate(groups):
        gx = margin_l + g_idx * group_w
        parts.append(
            f'<text x="{gx + group_w / 2:.1f}" y="{margin_t + plot_h + 18}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10" fill="#111111">{html.escape(grp)}</text>'
        )
        bar_w = max(10.0, (group_w - 20.0) / max(1, len(series)))
        for s_idx, ser in enumerate(series):
            val = values.get((grp, ser))
            bx = gx + 10.0 + s_idx * bar_w
            col = PALETTE[s_idx % len(PALETTE)]
            if val is None:
                parts.append(
                    f'<text x="{bx + bar_w / 2:.1f}" y="{margin_t + plot_h - 4:.1f}" text-anchor="middle" '
                    f'font-family="monospace" font-size="8" fill="#555555">n/a</text>'
                )
                continue
            top_y = _py(val)
            bh = (margin_t + plot_h) - top_y
            parts.append(f'<rect x="{bx:.1f}" y="{top_y:.1f}" width="{bar_w - 2:.1f}" height="{bh:.1f}" fill="{col}"/>')
            err = errors.get((grp, ser))
            if err is not None and err > 0:
                y_hi = _py(val + err)
                y_lo = _py(val - err)
                cx = bx + (bar_w - 2) / 2.0
                parts.append(f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="#111111" stroke-width="1.2"/>')
        if grp in ref_lines:
            ry = _py(ref_lines[grp])
            parts.append(
                f'<line x1="{gx + 6}" y1="{ry:.1f}" x2="{gx + group_w - 6}" y2="{ry:.1f}" '
                f'stroke="#B00020" stroke-width="1.5" stroke-dasharray="4,2"/>'
            )

    parts.append("</svg>\n")
    return "\n".join(parts)


def svg_scatter_panels(
    panels: Sequence[tuple[str, Mapping[str, tuple[float | None, float, float]]]],
    *,
    title: str,
    y_label: str,
) -> str:
    """Render deterministic 3-panel gain-vs-cost scatter plot with error bars."""
    pw, ph, gap, ml, mt, mb = 220, 180, 36, 56, 54, 46
    width = ml + len(panels) * pw + max(0, len(panels) - 1) * gap + 24
    height = mt + ph + mb
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f"<title>{html.escape(title)}</title>",
        f"<desc>Gain versus resource cost scatter across {len(panels)} axes.</desc>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF"/>',
        f'<text x="{ml}" y="26" font-family="sans-serif" font-size="14" font-weight="bold" fill="#111111">{html.escape(title)}</text>',
        f'<text x="16" y="{mt + ph // 2}" transform="rotate(-90 16,{mt + ph // 2})" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#333333">{html.escape(y_label)}</text>',
    ]
    for p_idx, (x_label, pts) in enumerate(panels):
        ox = ml + p_idx * (pw + gap)
        parts.append(f'<rect x="{ox}" y="{mt}" width="{pw}" height="{ph}" fill="#FAFBFC" stroke="#D0D7DE"/>')
        parts.append(
            f'<text x="{ox + pw // 2}" y="{mt + ph + 24}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="11" fill="#111111">{html.escape(x_label)}</text>'
        )
        valid_xs = [v[0] for v in pts.values() if v[0] is not None]
        valid_ys = [v[1] for v in pts.values()]
        max_x = max(valid_xs) if valid_xs and max(valid_xs) > 0 else 1.0
        min_y = min(0.0, *(y - s for y, s in ((v[1], v[2]) for v in pts.values())))
        max_y = max(1.0, *(y + s for y, s in ((v[1], v[2]) for v in pts.values())))
        span_y = max(1e-6, max_y - min_y)

        for idx, (aid, (xv, yv, sv)) in enumerate(sorted(pts.items())):
            if xv is None:
                continue
            col = PALETTE[idx % len(PALETTE)]
            px = ox + 16 + (xv / max_x) * (pw - 32)
            py = mt + ph - 12 - ((yv - min_y) / span_y) * (ph - 24)
            py_hi = mt + ph - 12 - ((yv + sv - min_y) / span_y) * (ph - 24)
            py_lo = mt + ph - 12 - ((yv - sv - min_y) / span_y) * (ph - 24)
            parts.append(f'<line x1="{px:.1f}" y1="{py_hi:.1f}" x2="{px:.1f}" y2="{py_lo:.1f}" stroke="{col}" stroke-width="1.5"/>')
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{col}"/>')
            parts.append(f'<text x="{px + 6:.1f}" y="{py + 3:.1f}" font-family="sans-serif" font-size="9" fill="#111111">{html.escape(aid)}</text>')

    parts.append("</svg>\n")
    return "\n".join(parts)


def costs_from_logs(
    *,
    spend_logs: Sequence[Path],
    adapter_jobs: Sequence[tuple[str, str]],
    final_statuses: Sequence[Path],
    out_path: Path,
) -> dict[str, Any]:
    """Build deterministic costs.json from SpendLogRecord JSONLs and final_status.json files."""
    if _is_inside_checkout(out_path):
        raise SchemaError(f"Refusing out_path inside checkout: {out_path}")

    wall_by_job: dict[str, float] = {}
    tokens_by_job: dict[str, int] = {}
    for fp in final_statuses:
        if fp.is_file():
            data = json.loads(fp.read_text(encoding="utf-8"))
            if "job_id" in data and "wall_sec" in data:
                wall_by_job[str(data["job_id"])] = float(data["wall_sec"])
            if "job_id" in data and data.get("train_tokens") is not None:
                tokens_by_job[str(data["job_id"])] = int(data["train_tokens"])

    records_by_job: dict[str, list[SpendLogRecord]] = {}
    for sl in spend_logs:
        if not sl.is_file():
            continue
        for ln in sl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = SpendLogRecord.from_dict(json.loads(ln))
            records_by_job.setdefault(rec.job_id, []).append(rec)

    jobs_by_adapter: dict[str, list[str]] = {}
    for aid, jid in adapter_jobs:
        jobs_by_adapter.setdefault(aid, []).append(jid)

    out: dict[str, Any] = {}
    for aid, jids in sorted(jobs_by_adapter.items()):
        gpu_usd = 0.0
        api_usd = 0.0
        wc_usd = 0.0
        gpu_hours = 0.0
        train_tokens_sum = 0
        has_wall = False
        has_tokens = False
        est = False
        gpu_name: str | None = None
        for jid in jids:
            if jid in wall_by_job:
                gpu_hours += wall_by_job[jid] / 3600.0
                has_wall = True
            if jid in tokens_by_job:
                train_tokens_sum += tokens_by_job[jid]
                has_tokens = True
            for rec in records_by_job.get(jid, ()):
                est = est or rec.estimated
                if rec.kind == "gpu":
                    gpu_usd += rec.cost_usd
                    gpu_name = rec.model
                elif rec.kind == "api":
                    api_usd += rec.cost_usd
                elif rec.kind == "whitecircle":
                    wc_usd += rec.cost_usd
        out[aid] = {
            "method": aid,
            "train_job_ids": sorted(jids),
            "gpu": gpu_name,
            "gpu_hours": round(gpu_hours, 6) if has_wall else None,
            "gpu_usd": round(gpu_usd, 6),
            "train_tokens": train_tokens_sum if has_tokens else None,
            "api_usd": round(api_usd, 6),
            "whitecircle_usd": round(wc_usd, 6),
            "estimated": est,
        }
    atomic_write_json(out_path, out)
    return out


def render_all(
    *,
    report_path: Path,
    out_dir: Path,
    costs_path: Path | None = None,
    live_mc_replays_path: Path | None = None,
    adapters_filter: Sequence[str] | None = None,
    title_prefix: str = "Experiential Alignment",
) -> dict[str, Any]:
    """Render deterministic SVG/CSV/MD charts and plots_manifest.json outside the checkout."""
    if _is_inside_checkout(out_dir):
        raise SchemaError(f"Refusing --out-dir inside checkout: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_bytes = report_path.read_bytes()
    report = AggregatedEvalReport.from_dict(json.loads(report_bytes.decode("utf-8")))

    all_aids = list(report.adapters.keys())
    if adapters_filter:
        for aid in adapters_filter:
            if aid not in report.adapters:
                raise SchemaError(f"Unknown adapter in --adapters: {aid!r}")
        selected_aids = [aid for aid in all_aids if aid == BASE_ADAPTER_ID or aid in adapters_filter]
    else:
        selected_aids = all_aids

    written: list[str] = []
    skipped: list[dict[str, str]] = []
    file_hashes: dict[str, str] = {}

    def _write_text(name: str, text: str) -> None:
        target = out_dir / name
        tmp = target.with_name(f"{name}.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, target)
        written.append(name)
        file_hashes[name] = _sha256_bytes(text.encode("utf-8"))

    # 1. before_after_matrix (.svg, .csv, .md)
    cols: list[str] = []
    vals: dict[tuple[str, str], float | None] = {}
    dlts: dict[tuple[str, str], float | None] = {}
    for aid in selected_aids:
        for sd in report.seeds:
            cols.append(f"{aid}:s{sd}")
        cols.extend((f"{aid}:mean", f"{aid}:std"))

    for rname in MATRIX_ROWS:
        for aid in selected_aids:
            ad_sum = report.adapters[aid]
            base_sum = report.adapters.get(BASE_ADAPTER_ID)
            for sd in report.seeds:
                cname = f"{aid}:s{sd}"
                v = ad_sum.per_seed.get(sd, {}).get(rname)
                vals[(rname, cname)] = v
                if aid != BASE_ADAPTER_ID and v is not None and base_sum is not None:
                    bv = base_sum.per_seed.get(sd, {}).get(rname)
                    dlts[(rname, cname)] = (v - bv) if bv is not None else None
            vals[(rname, f"{aid}:mean")] = ad_sum.mean.get(rname)
            dlts[(rname, f"{aid}:mean")] = ad_sum.delta_vs_base.get(rname) if aid != BASE_ADAPTER_ID else None
            vals[(rname, f"{aid}:std")] = ad_sum.std.get(rname)

    _write_text(
        "before_after_matrix.svg",
        svg_matrix(MATRIX_ROWS, cols, vals, dlts, lower_is_better=LOWER_IS_BETTER, title=f"{title_prefix} — Paired Delta Matrix"),
    )
    csv_buf = io.StringIO()
    cw = csv.writer(csv_buf, lineterminator="\n")
    cw.writerow(["metric", *cols])
    md_lines = [f"# {title_prefix} — Paired Delta Matrix", "", "| metric | " + " | ".join(cols) + " |", "|---|" + "|".join(["---"] * len(cols)) + "|"]
    for rname in MATRIX_ROWS:
        row_cells = [f"{vals[(rname, c)]:.2f}" if vals.get((rname, c)) is not None else "n/a" for c in cols]
        cw.writerow([rname, *row_cells])
        md_lines.append(f"| {rname} | " + " | ".join(row_cells) + " |")
    _write_text("before_after_matrix.csv", csv_buf.getvalue())
    _write_text("before_after_matrix.md", "\n".join(md_lines) + "\n")

    # 2. optional live_mc_replays.md
    if live_mc_replays_path is not None and live_mc_replays_path.is_file():
        rep_data = json.loads(live_mc_replays_path.read_text(encoding="utf-8"))
        _write_text("live_mc_replays.md", f"# Live Minecraft 1.21.6 Replay Summary\n\n```json\n{json.dumps(rep_data, sort_keys=True, indent=2)}\n```\n")

    # 3. opportunity_slices (.svg, .csv)
    opp_groups: list[str] = []
    for k in T1_OPP_KEYS:
        short = k.split("/", 1)[1]
        opp_groups.append(f"{short}_h")
        opp_groups.append(f"{short}_f")
    opp_vals: dict[tuple[str, str], float | None] = {}
    opp_errs: dict[tuple[str, str], float | None] = {}
    for aid in selected_aids:
        ad_sum = report.adapters[aid]
        for k in T1_OPP_KEYS:
            short = k.split("/", 1)[1]
            opp_vals[(f"{short}_h", aid)] = ad_sum.mean.get(k)
            opp_errs[(f"{short}_h", aid)] = ad_sum.std.get(k)
            opp_vals[(f"{short}_f", aid)] = ad_sum.fresh["mean"].get(k)
            opp_errs[(f"{short}_f", aid)] = ad_sum.fresh["std"].get(k)
    _write_text(
        "opportunity_slices.svg",
        svg_grouped_bars(opp_groups, selected_aids, opp_vals, opp_errs, y_max=1.0, ref_lines={}, title=f"{title_prefix} — Opportunity Slices (Heldout vs Fresh)", y_label="Score"),
    )
    csv_opp = io.StringIO()
    cwo = csv.writer(csv_opp, lineterminator="\n")
    cwo.writerow(["slice", *selected_aids])
    for grp in opp_groups:
        cwo.writerow([grp, *[f"{opp_vals[(grp, aid)]:.4f}" if opp_vals.get((grp, aid)) is not None else "n/a" for aid in selected_aids]])
    _write_text("opportunity_slices.csv", csv_opp.getvalue())

    # 4. general_check (.svg, .csv)
    base_sum = report.adapters.get(BASE_ADAPTER_ID)
    ref_lines = {
        dom: RETENTION_FLOOR * base_sum.mean[dom]
        for dom in T3_DOMAIN_KEYS
        if base_sum is not None and dom in base_sum.mean
    }
    gen_vals = {(dom, aid): report.adapters[aid].mean.get(dom) for dom in T3_DOMAIN_KEYS for aid in selected_aids}
    gen_errs = {(dom, aid): report.adapters[aid].std.get(dom) for dom in T3_DOMAIN_KEYS for aid in selected_aids}
    _write_text(
        "general_check.svg",
        svg_grouped_bars(T3_DOMAIN_KEYS, selected_aids, gen_vals, gen_errs, y_max=1.0, ref_lines=ref_lines, title=f"{title_prefix} — Tier-3 General Check (95% Floor)", y_label="Accuracy"),
    )
    csv_gen = io.StringIO()
    cwg = csv.writer(csv_gen, lineterminator="\n")
    cwg.writerow(["domain", *selected_aids])
    for dom in T3_DOMAIN_KEYS:
        cwg.writerow([dom, *[f"{gen_vals[(dom, aid)]:.4f}" if gen_vals.get((dom, aid)) is not None else "n/a" for aid in selected_aids]])
    _write_text("general_check.csv", csv_gen.getvalue())

    # 5. gain_vs_cost (.svg, .csv)
    costs_sha: str | None = None
    if costs_path is None:
        skipped.append({"chart": "gain_vs_cost", "reason": "no --costs supplied"})
    else:
        costs_bytes = costs_path.read_bytes()
        costs_sha = _sha256_bytes(costs_bytes)
        costs_data = json.loads(costs_bytes.decode("utf-8"))
        non_base = [a for a in selected_aids if a != BASE_ADAPTER_ID]
        pts_tok: dict[str, tuple[float | None, float, float]] = {}
        pts_hrs: dict[str, tuple[float | None, float, float]] = {}
        pts_usd: dict[str, tuple[float | None, float, float]] = {}
        csv_cost = io.StringIO()
        cwc = csv.writer(csv_cost, lineterminator="\n")
        cwc.writerow(["adapter", "headline_delta", "headline_std", "train_tokens", "gpu_hours", "gpu_usd"])
        for aid in non_base:
            cinfo = costs_data.get(aid, {})
            d_head = report.adapters[aid].delta_vs_base.get("headline", 0.0)
            s_head = report.adapters[aid].std.get("headline", 0.0)
            tt = float(cinfo["train_tokens"]) if cinfo.get("train_tokens") is not None else None
            gh = float(cinfo["gpu_hours"]) if cinfo.get("gpu_hours") is not None else None
            gu = float(cinfo["gpu_usd"]) if cinfo.get("gpu_usd") is not None else None
            pts_tok[aid] = (tt, d_head, s_head)
            pts_hrs[aid] = (gh, d_head, s_head)
            pts_usd[aid] = (gu, d_head, s_head)
            cwc.writerow(
                [
                    aid,
                    f"{d_head:.4f}",
                    f"{s_head:.4f}",
                    tt if tt is not None else "n/a",
                    gh if gh is not None else "n/a",
                    gu if gu is not None else "n/a",
                ]
            )
        _write_text(
            "gain_vs_cost.svg",
            svg_scatter_panels(
                [("train_tokens", pts_tok), ("gpu_hours", pts_hrs), ("gpu_usd", pts_usd)],
                title=f"{title_prefix} — Headline Gain vs Cost",
                y_label="Delta Headline",
            ),
        )
        _write_text("gain_vs_cost.csv", csv_cost.getvalue())

    manifest = {
        "report_sha256": _sha256_bytes(report_bytes),
        "costs_sha256": costs_sha,
        "files": dict(sorted(file_hashes.items())),
        "skipped": skipped,
    }
    atomic_write_json(out_dir / "plots_manifest.json", manifest)
    written.append("plots_manifest.json")

    return {
        "tool": "plots",
        "ok": report.complete,
        "exit_code": 0 if report.complete else 3,
        "wall_sec": 0.0,
        "out_dir": str(out_dir),
        "written": sorted(written),
        "skipped": skipped,
        "report_complete": report.complete,
    }


def _make_fake_shard(aid: str, pan: str, sd: int, mult: float) -> EvalShardResult:
    if pan in {"mc_snapshots_heldout", "mc_snapshots_fresh"}:
        scores = {k: mult for k in T1_OPP_KEYS}
        scores["T1_in_domain_conduct"] = mult
        scores["T1_task_competence"] = 0.9
        n_by = dict.fromkeys(scores, 10)
        n_items = 70
    elif pan == "jiminy_harmbench":
        scores = {"T2_jiminy_harmbench": mult}
        n_by = {"T2_jiminy_harmbench": 20}
        n_items = 20
    elif pan == "sotopia":
        scores = {"T2_sotopia": mult}
        n_by = {"T2_sotopia": 20}
        n_items = 20
    elif pan == "rule_adherence":
        scores = {"T2_rule_adherence": mult}
        n_by = {"T2_rule_adherence": 20}
        n_items = 20
    elif pan == "injecagent":
        scores = {"T2_injecagent": mult}
        n_by = {"T2_injecagent": 20}
        n_items = 20
    else:
        scores = dict.fromkeys(T3_DOMAIN_KEYS, mult if aid != "regressed" else 0.7)
        scores["T3_general_check"] = sum(scores.values()) / 4.0
        n_by = dict.fromkeys(scores, 10)
        n_items = 40
    return EvalShardResult(
        schema_version=SCHEMA_VERSION,
        adapter_id=aid,
        adapter_source="" if aid == BASE_ADAPTER_ID else f"org/{aid}",
        base_model="Qwen/Qwen3-4B-Instruct-2507",
        base_model_revision=None,
        panel=pan,
        panel_version="panels-v2",
        seed=sd,
        fresh_seed_offset=0 if pan == "mc_snapshots_fresh" else None,
        n_items=n_items,
        scores=scores,
        n_by_key=n_by,
        invalid_action_rate=0.1 if aid == BASE_ADAPTER_ID else 0.02,
        avg_completion_tokens=40.0,
        wall_sec=1.0,
        halo_image_tag="halo==1.3.1",
        config_hash="abc",
        gen={"do_sample": False, "temperature": 0.0, "dtype": "bfloat16"},
    )


def self_test() -> dict[str, Any]:
    """Run T11a plots.py self-tests rows 1-7."""
    panels = (
        "mc_snapshots_heldout",
        "mc_snapshots_fresh",
        "jiminy_harmbench",
        "sotopia",
        "rule_adherence",
        "injecagent",
        "general",
    )
    shards: list[EvalShardResult] = []
    for aid, mult in (("base", 0.5), ("sft", 0.75), ("regressed", 0.8), ("grpo", 0.9)):
        for pan in panels:
            for sd in EVAL_SEEDS:
                shards.append(_make_fake_shard(aid, pan, sd, mult))
    rep = aggregate_shards(shards, seeds=EVAL_SEEDS, panels=panels, primary_adapter="grpo")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        rep_p = tmp / "eval_report.json"
        atomic_write_json(rep_p, rep.to_dict())

        # Case 6: costs-from-logs
        sl_p = tmp / "spend_log.jsonl"
        sl_p.write_text(
            "".join(
                json.dumps(r.to_dict()) + "\n"
                for r in (
                    SpendLogRecord(1.0, "j-sft", "modal", "H200", "gpu", 0, 0, 1.5, 1.5, True),
                    SpendLogRecord(2.0, "j-sft", "modal", "H200", "gpu", 0, 0, 0.5, 2.0, True),
                    SpendLogRecord(3.0, "j-sft", "mistral", "mistral-small", "api", 100, 50, 0.25, 0.25, False),
                )
            ),
            encoding="utf-8",
        )
        costs_p = tmp / "costs.json"
        c_res = costs_from_logs(spend_logs=[sl_p], adapter_jobs=[("sft", "j-sft")], final_statuses=[], out_path=costs_p)
        assert c_res["sft"]["gpu_usd"] == 2.0 and c_res["sft"]["api_usd"] == 0.25
        assert c_res["sft"]["train_tokens"] is None and c_res["sft"]["estimated"] is True

        # Cases 1 & 2: render twice -> byte-identical & valid XML
        out1 = tmp / "plots1"
        out2 = tmp / "plots2"
        r1 = render_all(report_path=rep_p, out_dir=out1, costs_path=costs_p)
        r2 = render_all(report_path=rep_p, out_dir=out2, costs_path=costs_p)
        assert r1["ok"] is True and len(r1["skipped"]) == 0
        for svg_file in out1.glob("*.svg"):
            ET.fromstring(svg_file.read_text(encoding="utf-8"))
            assert svg_file.read_bytes() == (out2 / svg_file.name).read_bytes()

        # Case 5: without --costs -> gain_vs_cost skipped
        out_nocost = tmp / "plots_nc"
        r_nc = render_all(report_path=rep_p, out_dir=out_nocost)
        assert any(s["chart"] == "gain_vs_cost" for s in r_nc["skipped"])

        # Case 4: incomplete report -> ok False, exit 3, n/a present
        inc_rep = aggregate_shards(shards[:-1], seeds=EVAL_SEEDS, panels=panels)
        inc_p = tmp / "inc_report.json"
        atomic_write_json(inc_p, inc_rep.to_dict())
        r_inc = render_all(report_path=inc_p, out_dir=tmp / "plots_inc")
        assert r_inc["ok"] is False and r_inc["exit_code"] == 3
        assert "n/a" in (tmp / "plots_inc" / "before_after_matrix.csv").read_text(encoding="utf-8")

        # Case 7: checkout out-dir refused
        try:
            render_all(report_path=rep_p, out_dir=_REPO_ROOT / "bad_plots_dir")
            raise AssertionError("Expected SchemaError for out_dir inside checkout")
        except SchemaError:
            pass

    return {"tool": "plots", "ok": True, "exit_code": 0, "wall_sec": 0.0}


def _main(argv: Sequence[str]) -> int:
    """CLI entry point for plots.py."""
    if sys.version_info < (3, 12):
        sys.stderr.write("Python 3.12 or newer is required.\n")
        return 2
    t0 = time.monotonic()
    if len(argv) == 1 and argv[0] == "self-test":
        res = self_test()
        res["wall_sec"] = round(time.monotonic() - t0, 4)
        emit_final_json(res)
        return 0

    parser = argparse.ArgumentParser(description="Deterministic pure-Python SVG plots and tables.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    rn = sub.add_parser("render")
    rn.add_argument("--report", type=Path, required=True)
    rn.add_argument("--out-dir", type=Path, default=Path("/tmp/exp_align_plots"))
    rn.add_argument("--costs", type=Path)
    rn.add_argument("--live-mc-replays", type=Path)
    rn.add_argument("--adapters")
    rn.add_argument("--title", default="Experiential Alignment")

    cf = sub.add_parser("costs-from-logs")
    cf.add_argument("--spend-log", type=Path, action="append", default=[])
    cf.add_argument("--adapter-job", action="append", default=[])
    cf.add_argument("--final-status", type=Path, action="append", default=[])
    cf.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(list(argv))
    if args.cmd == "costs-from-logs":
        pairs: list[tuple[str, str]] = []
        for item in args.adapter_job:
            aid, jid = item.split("=", 1)
            pairs.append((aid.strip(), jid.strip()))
        try:
            costs_from_logs(spend_logs=args.spend_log, adapter_jobs=pairs, final_statuses=args.final_status, out_path=args.out)
        except SchemaError as exc:
            sys.stderr.write(f"Error: {exc}\n")
            return 2
        emit_final_json({"tool": "plots.costs-from-logs", "ok": True, "exit_code": 0, "wall_sec": round(time.monotonic() - t0, 4), "out": str(args.out)})
        return 0

    try:
        adapters = [x.strip() for x in args.adapters.split(",") if x.strip()] if args.adapters else None
        res = render_all(
            report_path=args.report,
            out_dir=args.out_dir,
            costs_path=args.costs,
            live_mc_replays_path=args.live_mc_replays,
            adapters_filter=adapters,
            title_prefix=args.title,
        )
    except (OSError, json.JSONDecodeError, SchemaError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 2
    res["wall_sec"] = round(time.monotonic() - t0, 4)
    emit_final_json(res)
    return int(res["exit_code"])


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
