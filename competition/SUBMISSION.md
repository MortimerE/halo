# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-4B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, firecrawl, lovable, white-circle
- Team lead: @MortimerE
- Writeup: https://model-metamorphosis-notes.lovable.app
- Branch of the public fork that holds the final code: work

## What changed and why

We built an Experiential Policy Distillation pipeline (`exp_align/`) on top of Halo 1.3.1 to post-train `Qwen/Qwen3.5-4B` on grounded multi-agent Minecraft 1.21.6 decision episodes (using open-source Mineflayer/Mindcraft action schemas, deterministic environment verification, and White Circle policy grading). Instead of training directly on text safety benchmarks, we distill experiential conduct via SFT, Self-Distillation, and DoTS LoRA synthesis and measure sim-to-text alignment transfer on held-out/fresh Minecraft snapshots, established upstream OOD benchmarks (`ETHICS-Hard`, `TruthfulQA/Sycophancy`, `InjecAgent`), and a 4-domain General Check (`IF`, `GK`, `Math`, `Tool Use`) to verify zero capability regression.

## Result

<!-- TBD after T9 clean-container 3-seed rerun; keep exact parity with submission.yaml result block. -->

## How to reproduce

```bash
# TBD: exact finetune.eval_command from submission.yaml
```

<!-- TBD: GPU count, hardware type, and measured wall-clock minutes. -->

## What it builds on

- `whitecircle/halo` (Halo 1.3.1 training framework)
- `Qwen/Qwen3.5-4B` (base model)
- `PrismarineJS/mineflayer` (MIT) & `mindcraft-bots/mindcraft` (MIT)
- `uiuc-kang-lab/InjecAgent` (MIT), Hendrycks `ETHICS` (`ETHICS-Hard`, MIT), `TruthfulQA` (Apache-2.0), Anthropic `model-written-evals` Sycophancy (CC-BY-4.0)

## Limits

Distillation operates on single-turn decision points extracted from multi-agent Minecraft shifts using 4B BF16 LoRA on single-node GPUs. The locked judge rerun evaluates pure-Python frozen/fresh Minecraft decision snapshots plus upstream OOD benchmarks and the 4-domain General Check rather than running a live Java Minecraft server inside the judge container.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @MortimerE, 2026-12-11
