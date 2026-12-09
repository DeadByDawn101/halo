# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Best-use tracks: `modal`, `nebius`
- Team lead: `@DeadByDawn101`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `google/gemma-4-E4B-it` in two stages on `NVIDIA H100 80GB HBM3` (Modal) to improve verifiable agentic tool-calling, Cedar authorization policy synthesis, Python debugging, SQL, and defensive security reasoning. Stage 1 (`v2-SFT`, `600` steps of text `language_model` LoRA, `34,881,536` trainable parameters) trained on our `91,617`-row multi-pillar dataset (`deadbydawn101/Halo-Comp-Gemma4-E4B-GeminiCLI-Dataset`), reducing held-out perplexity on 80 disjoint `eval.jsonl` rows from `14.87` to `3.12`. Stage 2 (`v3-GRPO`, `80` steps) lifted 3-seed held-out verifiable pass rate to `77.08%` (`+12.50%` over base), and Stage 3 (`v4-GRPO-H100`, `+160` steps, `lr=3e-6`) lifted it further to `83.33%` (`+18.75%` over base; `87.5%` on seeds 43 and 44) while keeping held-out perplexity at `3.14`.

## Result

- Headline metric: `verifiable_task_pass_rate` (`%`, 16-task held-out verifiable suite, seeds `42, 43, 44`, `temperature=0.2`, `top_p=0.95`, `NVIDIA H100 80GB HBM3`, `--report_to=none`)
  - Base (`google/gemma-4-E4B-it`): `64.58%` (`42: 10/16`, `43: 11/16`, `44: 10/16`)
  - `v2-SFT` (`600` steps): `62.50%` (`42: 11/16`, `43: 9/16`, `44: 10/16`)
  - `v3-GRPO` (`80` steps on `v2-SFT`): `77.08%` (`42: 12/16`, `43: 12/16`, `44: 13/16`; `+12.50%` vs base)
  - `v4-GRPO-H100` (`+160` steps on `v3-GRPO`): `83.33%` (`42: 12/16`, `43: 14/16`, `44: 14/16`; `+18.75%` vs base)
- Secondary metric: held-out NLL and perplexity on 80 disjoint `eval.jsonl` rows
  - Base: loss `2.6991`, perplexity `14.87`
  - `v2-SFT`: loss `1.1382`, perplexity `3.12`
  - `v3-GRPO`: loss `1.1398`, perplexity `3.13` (`-11.74` perplexity vs base)
  - `v4-GRPO-H100`: loss `1.1442`, perplexity `3.14` (`-11.73` perplexity vs base)

## How to reproduce

```bash
modal run competition/modal_phase_e_grpo_b200.py
```

Requires `1` NVIDIA H100 80GB GPU on Modal (~39 minutes for GRPO + 3-seed evaluation; ~30 minutes for Stage 1 SFT via `modal run competition/modal_phase_b_v2_and_eval.py`).

## What it builds on

- `google/gemma-4-E4B-it` (base model, Gemma license)
- `https://github.com/RavenXAILabs/mlx-consciousness-vector/tree/feat/halo-super-repo` (`Apache-2.0`, commit `18f2b0d36d446c5dcb557aaa1e03c88c0331bae7`)
- `harness-hub/UltraTerminal` (`bundles/cyber-authorization.tar.gz`, `Apache-2.0` subset)
- `Vyber07/cyber-security` (`Apache-2.0` subset)
- `xai-org/grok-build` (`Apache-2.0`)

## Limits

- Evaluation covers a 16-task deterministic verifiable suite and an 80-row held-out perplexity split; full Terminal-Bench-2.0 Docker rollouts were not run on the Gemma-4 E4B checkpoint.
- LoRA adapters target only the text `language_model` linear projections (`vision_tower` and `audio_tower` remain frozen).

- Pinned Modal scripts instantiate TRL `SFTTrainer` and `GRPOTrainer` directly.
