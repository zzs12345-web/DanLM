# -*- coding: utf-8 -*-
"""Compatibility regression tests against captured reference truth.

NumPy-only checks (token ordering, tribute, complete candidate sets, consecutive-play
comparison) always run. Model Q-value checks run only when the original checkpoint is
available via DANLM_CKPT and are explicitly skipped otherwise (weights are not
redistributed here).

Run:  python tests/test_compat.py
  or: python -m pytest tests/test_compat.py -q
Q checks: DANLM_CKPT=/path/to/dansformer_v1_best_eval.pt python tests/test_compat.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from danlm.encoder import DanTokenizer, play_to_feat
from danlm.combos import gen_moves

FIX = os.path.join(os.path.dirname(__file__), "reference.json")
DATA = json.load(open(FIX, encoding="utf-8"))
TOL = 1e-4
CKPT = os.environ.get("DANLM_CKPT")


def _row_sig(cards, ptype, key):
    return (tuple(sorted(cards)), ptype, key)


# ---------------- NumPy-only checks ----------------
def test_ordering():
    for case in DATA["ordering"]:
        tk = DanTokenizer(case["level"], case["my_seat"])
        tk.observe_play(case["seat"], case["cards"], case["ptype"],
                        case["key_rank"], rest=case["rest"])
        got = tk.decision_tokens()
        assert got == case["expected_tokens"], (
            f"{case['name']}: token mismatch\n got={got}\n exp={case['expected_tokens']}")


def test_jokerbomb_no_rank():
    f = play_to_feat([52, 52, 53, 53], 10, 14)
    assert not f[65:80].any(), "joker bomb must have an all-zero rank suffix"
    case = next(c for c in DATA["ordering"] if c["name"] == "lev2_jokerbomb")
    tk = DanTokenizer(case["level"], case["my_seat"])
    tk.observe_play(case["seat"], case["cards"], 10, 14, rest=case["rest"])
    toks = tk.decision_tokens()
    i = toks.index(69)   # <Jokerbomb>
    assert 5 <= toks[i + 1] <= 58, "no rank token after <Jokerbomb>"


def test_tribute():
    for case in DATA["tribute"]:
        tk = DanTokenizer(case["level"], case["my_seat"])
        tk.observe_tribute([tuple(r) for r in case["records"]], anti=case["anti"])
        got = tk.decision_tokens()
        assert got == case["expected_tokens"], (
            f"{case['name']} seat{case['my_seat']}: tribute token mismatch\n"
            f" got={got}\n exp={case['expected_tokens']}")


def test_candidates():
    for case in DATA["candidates"]:
        moves = gen_moves(case["hand"], case["level"], None)
        got = {_row_sig(m.cards, m.type, m.key_rank) for m in moves}
        exp = {_row_sig(r["cards"], r["ptype"], r["key"]) for r in case["expected_rows"]}
        missing, extra = exp - got, got - exp
        assert not missing and not extra, (
            f"{case['name']}: candidate set mismatch "
            f"(ref={len(exp)} got={len(got)} missing={len(missing)} extra={len(extra)})\n"
            f" missing样例={list(missing)[:5]}\n extra样例={list(extra)[:5]}")


def test_beats_natural_rank():
    for case in DATA["beats"]:
        lv = case["level"]
        lead = next(m for m in gen_moves(case["lead_hand"], lv, None)
                    if m.type == case["lead_ptype"])
        follow = gen_moves(case["follow_hand"], lv, lead)
        if case["follow_should_be_pass_only"]:
            assert len(follow) == 1 and follow[0].type == 0, (
                f"{case['name']}: lower consecutive play must not beat higher "
                f"(natural-rank comparison), got {len(follow)} moves")


# ---------------- Model check (requires checkpoint) ----------------
def test_q_agreement():
    if not CKPT or not os.path.exists(CKPT):
        import pytest
        pytest.skip("DANLM_CKPT not set / not found; checkpoint not redistributed")
    import torch
    from danlm.model import load_dansformer
    torch.set_num_threads(4)
    net = load_dansformer(CKPT)
    net.eval()
    triples = DATA["triples"]
    assert triples, "no Q fixtures"
    worst = 0.0
    mismatches = []
    for t in triples:
        toks = t["tokens"]
        feats = np.asarray(t["feats"], dtype=np.float32)
        if feats.ndim == 2:
            feats = feats[None]
        ref_q = np.asarray(t["q"], dtype=np.float32)
        with torch.no_grad():
            q = net(torch.tensor([toks], dtype=torch.long),
                    torch.tensor([max(len(toks), 1)]),
                    torch.tensor(feats))[0].numpy()
        assert q.shape == ref_q.shape, f"dec{t['dec']}: shape {q.shape} vs {ref_q.shape}"
        diff = float(np.max(np.abs(q - ref_q)))
        worst = max(worst, diff)
        if diff >= TOL or int(np.argmax(q)) != int(np.argmax(ref_q)):
            mismatches.append((t["dec"], diff, int(np.argmax(q)), int(np.argmax(ref_q))))
    assert not mismatches, (
        f"Q agreement failed on {len(mismatches)}/{len(triples)} decisions "
        f"(tol={TOL}); worst={worst:.2e};样例={mismatches[:5]}")
    print(f"\nQ agreement: {len(triples)}/{len(triples)} decisions, "
          f"max abs diff {worst:.2e} (< {TOL}); argmax all match")


_NUMPY_TESTS = [test_ordering, test_jokerbomb_no_rank, test_tribute,
                test_candidates, test_beats_natural_rank]

if __name__ == "__main__":
    failed = 0
    for fn in _NUMPY_TESTS:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    if CKPT and os.path.exists(CKPT):
        try:
            test_q_agreement()
            print("PASS test_q_agreement")
        except AssertionError as e:
            failed += 1
            print(f"FAIL test_q_agreement: {e}")
    else:
        print("SKIP test_q_agreement (DANLM_CKPT not set)")
    total = len(_NUMPY_TESTS) + (1 if CKPT and os.path.exists(CKPT) else 0)
    print(f"\n{total - failed}/{total} passed")
    sys.exit(1 if failed else 0)
