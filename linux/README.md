# DanLM on Linux — community inference reproduction

Run the **DanLM `dansformer_v1`** Guandan (掼蛋) RL model on **Linux**, without the
original macOS/arm64 `danzero` `.so` binaries.

> **Community reproduction, not official.** This is an independent, clean-room
> PyTorch reimplementation of the inference path, built to interoperate with the
> publicly released checkpoint. All credit for the model, training method, and
> original engine goes to the DanLM authors ([dashidhy/DanLM](https://github.com/dashidhy/DanLM)).

---

## Why this exists

The original repo ships the `danzero` engine/encoding as **macOS / Python-3.12
`.so`** files. They cannot be imported on Linux at all (ABI tag mismatch), and no
Linux build or encoding source is provided. This package reconstructs the
**inference path only** (network + tokenizer + feature encoder + move rules) in
pure Python, so the model can be served from Linux for research and evaluation.

## Installation

From this `linux/` directory:

```bash
python -m pip install -r requirements.txt
```

CPU torch is sufficient. The model weights are **not** redistributed here —
download `dansformer_v1_best_eval.pt` from the original
[dashidhy/DanLM](https://github.com/dashidhy/DanLM) repo (non-commercial license)
and point `DANLM_CKPT` at it.

## Usage

```bash
export DANLM_CKPT=/path/to/dansformer_v1_best_eval.pt

# Watch four DanLM agents play a full game (no server needed):
python examples/selfplay.py

# Run the compatibility regression tests:
python tests/test_compat.py
```

`tests/test_compat.py` runs the NumPy-only checks (token ordering, tribute,
complete candidate sets, consecutive-play comparison) without a checkpoint. The
model Q-value checks run only when `DANLM_CKPT` is set and are explicitly skipped
otherwise. It also works under pytest: `python -m pytest tests/ -q`.

## Validation (agreement within a stated tolerance)

Verified against activations and decisions captured from the original engine on
its native platform. Q-values **agree within a stated tolerance** (float32
rounding noise) — this is not a bit-exact claim:

| Check | Result |
|---|---|
| Per-decision Q-values (63 recorded decisions) | **63/63** agree, max abs diff `3.6e-6` (tolerance `1e-4`) |
| Selected action (argmax) | **63/63** match |
| Token streams (card ordering, tribute, finished/wind) | exact on all recorded fixtures |
| Complete legal candidate sets (7 hands) | exact feature-row match |

### Fixture provenance

`tests/reference.json` holds reference truth captured from the original
DanLM engine (macOS/arm64 `danzero`) via instrumentation:

- **ordering / tribute / candidates / comparison** — card ordering at multiple
  levels with wildcards, full-house wildcard allocation, ace-low / wildcard
  straight flushes, joker-bomb encoding, single / double / anti-tribute token
  streams from all four seat perspectives, complete legal candidate sets, and
  consecutive-play comparison.
- **triples** — `(tokens, feats, Q)` recorded from the reference agent on the
  seed-11 game (the 60-decision validation set) plus blind-spot decisions
  (joker bomb, straight flush, high-level wildcard bomb).

The fixtures are committed so the tests are reproducible **without** the original
engine. The token / candidate / tribute / comparison tests assert exact equality
against this captured data; the Q-value test asserts agreement within `1e-4` and
matching argmax.

## What's inside

```
danlm/
  model.py     Dansformer network (SiLU MLPs, RoPE + per-head QK-norm, pre-norm).
               Loads the original checkpoint with strict=True (53 tensors).
  encoder.py   91-token vocabulary, 134-dim hand/action features, DanTokenizer.
  combos.py    Complete Guandan move enumeration + comparison rules.
examples/
  selfplay.py  Four DanLM agents play a full game (no server needed).
tests/
  test_compat.py   Compatibility regression runner (NumPy-only + optional model checks).
  reference.json   Captured reference truth (tokens / candidates / tribute / Q triples).
```

### Encoding spec

- **134-dim feature** = `[ hand 54 | action 80 ]`
- **80-dim action row** = `[ card-count 54 | play-type one-hot 11 | key-rank one-hot 15 ]`
  (pass and joker bomb have an all-zero rank suffix).
- **Token stream** = `[level_rank]` then per event `[player, play_type, key_rank, card_tokens…]`
  (relative seat perspective — the deciding player is always `P0`); pass = `[player, <Pass>]`;
  trick-end `<sub>` / wind-intercept `<wind>` use a dynamic pass threshold.
- **Card order within a play**: singles/pairs/triples/ordinary bombs by physical card ID
  (suit-major); full houses allocate wildcards to the triple/pair by declared role, naturals
  before wildcards within each group; straights/tubes/plates/straight flushes by declared
  sequence position (including ace-low `A2345`), wildcards filling gaps; joker bomb has no
  rank token.
- **Tribute**: single give `[86, P_receiver, P_giver, card]`; double give
  `[86, 88, P_giver, card]`; return `[87, P_receiver, P_giver, card]`; anti-tribute uses
  self-directed sentinel records (`card=-1` → big-joker token), no return.
- Play types: `pass, single, double, triple, fullhouse, tube(连对), plate(钢板),
  straight, normalbomb, flushbomb, jokerbomb`.

## Known limitations

Tribute / return-tribute, `<Finished>`, and wind-intercept tokens are replicated and
fixture-verified for the captured cases. The move generator and tokenizer match the
reference on all recorded fixtures; broader end-to-end equivalence across every game
state is not claimed. This is an inference reproduction, not a training environment.

## AI-assisted development

This contribution was developed with AI assistance using **OpenClaw** (an AI
assistant framework) powered by the **deepseek-flash** model. Development was
directed and reviewed by the repository owner.

## License / attribution

This directory is a community reproduction / derivative of the DanLM inference path
and inherits the upstream terms: **Apache License 2.0 with the non-commercial
restriction** — see the root [`LICENSE`](../LICENSE) (Section 10). Non-commercial use
only (research, personal, educational, evaluation); commercial use requires the
original copyright holder's written permission. Model weights are not included;
obtain them from the upstream repository under its license. Not an official DanLM
release — all credit to the DanLM authors.
