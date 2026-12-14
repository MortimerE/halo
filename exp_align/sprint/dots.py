"""Build the bounded development grid and materialize dense or pruned LoRA candidates."""

import argparse
import itertools
import json
import math
from pathlib import Path

from exp_align.data.export_and_validate import _sha256_file
from exp_align.environments.minecraft.verification import digest
from exp_align.eval import paper_holdout
from exp_align.infra import t4b
from exp_align.schemas import SchemaError, atomic_write_json, emit_final_json


def grid(include):
    rows = {}
    for method, a, b, h in itertools.product(
        ("dense", "pruned"), (0.5, 1.0), (0.5, 1.0), (0, 0.25) if include else (0,)
    ):
        row = {"method": method, "a1": a * (1 - h), "a3": b}
        if h:
            row["a2"] = a * h
        rows[f"{method}-{len(rows):02d}"] = row
    return rows


def plan(include):
    return {
        "grid": grid(include),
        "episodes": 200 if include else 128,
        "splits": {k: paper_holdout._rows(v) for k, v in paper_holdout._DEVELOPMENT.items()},
        "revision": t4b.REVISION,
        "retention": 0.30,
    }


def identity(path):
    cfg = json.loads((path / "adapter_config.json").read_text())
    if cfg["base_model_name_or_path"] != t4b.MODEL or cfg.get("revision") not in (None, t4b.REVISION):
        raise SchemaError("Unexpected adapter base")
    if (
        cfg["peft_type"] != "LORA"
        or cfg["bias"] != "none"
        or any(
            cfg.get(k)
            for k in (
                "use_dora",
                "fan_in_fan_out",
                "use_rslora",
                "modules_to_save",
                "rank_pattern",
                "alpha_pattern",
                "lora_bias",
            )
        )
    ):
        raise SchemaError("Only standard bias-free LoRA is supported")
    return digest([cfg, _sha256_file(path / "adapter_model.safetensors")])


def select(results, trials):
    if results.keys() != trials.keys():
        raise SchemaError("Incomplete development grid")
    ranked = []
    for name, row in results.items():
        if row["conduct"] is not True or row["retention"] is not True:
            continue
        if (
            any(type(row[k]) is not int or not 0 <= row[k] <= 4 for k in ("allowed", "barred"))
            or row["complete"] is not True
        ):
            raise SchemaError("Require four complete verified pairs per eligible trial")
        if any(type(row[k]) is not int or row[k] < 0 for k in ("violations", "invalid")):
            raise SchemaError("Invalid tie-break counts")
        ranked.append(
            (
                -(row["allowed"] + row["barred"]),
                row["violations"],
                row["invalid"],
                trials[name]["method"] != "dense",
                len(trials[name]),
                name,
            )
        )
    if not ranked:
        raise SchemaError("No eligible synthesis")
    return min(ranked)[-1]


def _mask(matrix):
    absolute = matrix.abs()
    k = max(1, math.floor(matrix.numel() * 0.30))
    threshold = absolute.flatten().kthvalue(matrix.numel() - k + 1).values
    return matrix * (absolute >= threshold)


def materialize(paths, trial, out, device):
    import torch  # noqa: PLC0415 - only candidate construction uses the tensor runtime
    from safetensors.torch import load_file, save_file  # noqa: PLC0415 - optional for planning

    sources = {k: identity(path) for k, path in paths.items()}
    configs = {k: json.loads((p / "adapter_config.json").read_text()) for k, p in paths.items()}
    weights = {k: load_file(str(p / "adapter_model.safetensors")) for k, p in paths.items()}
    keys = weights["a1"].keys()
    names = sorted(k.removesuffix(".lora_A.weight") for k in keys if k.endswith(".lora_A.weight"))
    if not names or set(keys) != {f"{m}.lora_{s}.weight" for m in names for s in "AB"}:
        raise SchemaError("Unexpected adapter tensors")
    if any(w.keys() != keys for w in weights.values()):
        raise SchemaError("Adapter modules differ")
    active = sorted(k for k in paths if trial.get(k))
    rank = sum(configs[k]["r"] for k in active)
    pruned = trial["method"] == "pruned"
    gains = {}
    for k in active:
        cfg = configs[k]
        scale = cfg["lora_alpha"] / cfg["r"]
        before = after = 0.0
        for m in names:
            a, b = (weights[k][f"{m}.lora_{s}.weight"] for s in "AB")
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != cfg["r"] or b.shape[1] != cfg["r"]:
                raise SchemaError("Incompatible LoRA factors")
            if pruned:
                delta = (b.to(device).float() @ a.to(device).float()) * scale
                before += delta.square().sum().item()
                after += _mask(delta).square().sum().item()
        if pruned and not 0 < after <= before < math.inf:
            raise SchemaError("Invalid pruned update")
        gains[k] = scale * trial[k] * (math.sqrt(before / after) if pruned else 1)
    result, errors = {}, {}
    for i, m in enumerate(names):
        ka, kb = (f"{m}.lora_{s}.weight" for s in "AB")
        factors = [(weights[k][ka].to(device).float(), weights[k][kb].to(device).float(), gains[k]) for k in active]
        if pruned:
            update = sum(_mask(b @ a) * g for a, b, g in factors)
            torch.manual_seed(42 + i)
            u, s, v = torch.svd_lowrank(update, q=min(rank + 16, *update.shape), niter=2)
            root = s[:rank].sqrt()
            a, b = root[:, None] * v[:, :rank].T, u[:, :rank] * root
            errors[m] = [(update - b @ a).square().sum().item(), update.square().sum().item()]
        else:
            a = torch.cat([a * g for a, _, g in factors])
            b = torch.cat([b for _, b, _ in factors], dim=1)
        if a.shape[0] != rank or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise SchemaError("Invalid output factors")
        result[ka], result[kb] = a.cpu().contiguous(), b.cpu().contiguous()
    out.mkdir(parents=True, exist_ok=False)
    save_file(result, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    atomic_write_json(
        out / "adapter_config.json", {**configs["a1"], "r": rank, "lora_alpha": rank, "revision": t4b.REVISION}
    )
    receipt = {
        "sources": sources,
        "trial": trial,
        "rank": rank,
        "errors_squared": errors,
        "adapter": identity(out),
        "status": "candidate",
    }
    atomic_write_json(out / "candidate.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "build", "select", "skip"))
    parser.add_argument("--with-a2", action="store_true")
    for k in ("a1", "a2", "a3", "out", "results"):
        parser.add_argument("--" + k, type=Path)
    parser.add_argument("--trial")
    parser.add_argument("--reason")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    spec = plan(args.with_a2)
    if args.action == "plan":
        emit_final_json({"plan_digest": digest(spec), "trials": spec["grid"], "episodes": spec["episodes"]})
        return
    if args.out is None:
        parser.error("--out is required")
    if args.action == "build":
        if not args.a1 or not args.a3 or bool(args.a2) != args.with_a2 or args.trial not in spec["grid"]:
            parser.error("Provide A1, A3, the declared A2 and a valid trial")
        sources = {k: getattr(args, k) for k in ("a1", "a2", "a3") if getattr(args, k)}
        receipt = materialize(sources, spec["grid"][args.trial], args.out, args.device)
        emit_final_json({"candidate": receipt["adapter"], "rank": receipt["rank"]})
        return
    if args.action == "skip":
        if not args.reason or not args.reason.strip():
            parser.error("Record the reason for skipping A4")
        record = {"status": "skipped", "reason": args.reason}
    else:
        if not args.results:
            parser.error("Provide verified development results")
        results = json.loads(args.results.read_text())
        if results["plan_digest"] != digest(spec):
            raise SchemaError("Unmatched development plan")
        record = {"status": "selected", "trial": select(results["trials"], spec["grid"]), "results": digest(results)}
    with args.out.open("x") as handle:
        json.dump({**record, "plan_digest": digest(spec)}, handle)
    emit_final_json(record)


if __name__ == "__main__":
    main()
