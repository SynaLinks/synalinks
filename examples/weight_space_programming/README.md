# Add a rule to a trained network, then replay the patch on another

`RLMOptimizer` edits a `NeuralNetwork` in weight space inside `program.fit()`. Here it adds
a rule to a network that already works, without breaking it. The patch program it writes is
then replayed, without the agent, on a second network trained from another seed.

- **Networks A and B.** Each is 2-8-2 ReLU, trained by plain NumPy backprop to label a
  point "right" when x > 0. Their internals differ.
- **The new rule.** Points with y > 1 are "right" too.
- **What `fit` gets.** 48 labelled points for training and 48 for validation, through one
  RLM agent session with 10 `evaluate` calls.
- **What the optimizer accepts.** A patch is accepted only if it rebuilds in safe mode,
  keeps the reward of every training sample the network already handled best, and
  predicts the same on two reparametrized copies of A.
- **Scoring**, on 2,000 fresh points:
  - **band**: accuracy where y > 1;
  - **kept**: the share of other points whose label did not change.

```sh
pip install -e ".[neural]"              # from this checkout, with Keras and JAX
python examples/weight_space_programming/run.py --model codex/default --effort medium \
    --out examples/weight_space_programming/results/codex_seed0.json
python -m pytest examples/weight_space_programming/run_test.py   # scripted agent, no LM
```

`codex/...` runs on a ChatGPT subscription through `OAuthLanguageModel`. Any
`LanguageModel` works.

## Success criteria (written 2026-12-09, after seed 0 and before seeds 1-2 and the baselines)

An accepted session succeeds when, on 2,000 fresh points:
1. A after `fit`: band ≥ 0.9 and kept ≥ 0.99.
2. B with the patch replayed (no agent, no data): band ≥ 0.9 and kept ≥ 0.99.

The claim holds if both criteria are met by at least 2 of the 3 codex seeds (0, 1, 2), and if
neither baseline meets criterion 2. The baselines are random search with the same 10
evaluations, and gradient fine-tuning on the same 48 points; each is carried to B by adding
its weight change to B. A budget-0 run is reported without a criterion.

## Results (`codex/default`, reasoning effort medium, 10 evaluations)

| run | evaluations used | A after `fit`: band / kept | B, patch replayed: band / kept | criteria met |
|---|---|---|---|---|
| seed 0 (before the criteria) | 3 | 0.945 / 1.000 | 0.951 / 1.000 | yes |
| seed 1 | 3 | 1.000 / 0.997 | 1.000 / 1.000 | yes |
| seed 2 | 2 | 0.869 / 1.000 | 0.869 / 1.000 | no (band < 0.9) |
| seed 0, budget 0 | 0 | rejected (invalid), A unchanged | n/a | n/a |

Before any edit, band is 0.460 on A and 0.464 on B, with kept 1.000.

All three sessions with evaluations were accepted, and their transfer checks passed. Every
patch adds one hidden unit that fires only when y > 1, so no other label can change and the
patch replays on B unchanged. Seed 2 chose a gain too weak to win just above y = 1. The
budget-0 patch imported Keras without selecting a backend. Keras attempted to load
TensorFlow, which was unavailable in the replay sandbox. The validity gate rejected the
patch before scoring and left A untouched. A patch that imports Keras should set
`os.environ["KERAS_BACKEND"] = "numpy"` before its first Keras import.

**Baselines** (`baselines.py`, no LM, same seeds and data). Each weight change is carried to
B by adding it to B's weights:

| method | A: band / kept | B (+ the same weight change): band / kept |
|---|---|---|
| random search, 10 evaluations, σ ∈ {0.1, 0.3, 1} | at best 0.68 / 0.91 | 0.41-0.69 / 0.78-1.00 |
| fine-tune on the 48 points | 0.92-0.98 / 0.90-0.99 | 0.44-0.50 / 0.92-0.96 |

Two of three Codex seeds meet both criteria, including the initial pilot. Neither baseline
meets criterion 2 on any seed. Fine-tuning fixes A as well, but it changes up to 10% of the
old labels, and its weight change does nothing on B.

Three seeds is a small sample. The repeated study is the research appendix,
`examples/weight_space_editor/`: 16 live sessions (15 Haiku, 1 codex) that add 4 rules in
sequence to a looped graph network, with transfer to a gradient-trained checkpoint and
matched-budget baselines. There, the transfer gate rejected all 3 patches that relied on
one checkpoint's internals, including 1 that transferred to the test checkpoint only by
luck.
