# -*- coding: utf-8 -*-
"""Guandan move enumeration and comparison for the DanLM card space.

Cards are integers 0..53 (suits H=0/S=1/C=2/D=3, rank = c % 13; 52 = small joker,
53 = big joker). The heart level card is the wildcard. `tube` = three consecutive
pairs, `plate` = two consecutive triples. `key_rank` is the natural rank index used
by the 80-dim action feature; level promotion applies only to single/pair/triple/
full-house/bomb comparison, never to consecutive plays.

Comparison rules:
- Same type and length compare by order key (level rank promoted above A, jokers highest).
- Bombs beat non-bombs; bomb tiers: 4 < 5 < straight-flush < 6 < ... < 10 < joker-bomb.
- Following must beat the lead or pass; leading may play any non-pass combination.

The candidate set is complete: every physical-card variant and wildcard alternative
is enumerated (a wildcard may declare as any non-joker rank), level cards participate
in sequences with their natural rank, and a natural same-suit five-card run is offered
only as a straight flush. Rows are deduplicated by feature signature
(sorted cards, play type, key rank).
"""

from __future__ import annotations

from itertools import combinations, product
from typing import List, Optional

from .encoder import (STRAIGHT_SEQS, TUBE_SEQS, PLATE_SEQS,
                      card_rank, card_suit, is_wildcard, order_of_rank)

PASS, SINGLE, DOUBLE, TRIPLE, FULLHOUSE, TUBE, PLATE, STRAIGHT, \
    NORMALBOMB, FLUSHBOMB, JOKERBOMB = range(11)

_BOMB_TIER = {4: 0, 5: 1, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7}
_SFLUSH_TIER = 2
_ROCKET_TIER = 99


class Move:
    """A play: type, key_rank (natural rank index), order_key (comparison), cards."""

    __slots__ = ("type", "key_rank", "order_key", "cards", "size")

    def __init__(self, mtype, key_rank, order_key, cards):
        self.type = mtype
        self.key_rank = key_rank
        self.order_key = order_key
        self.cards = list(cards)
        self.size = len(self.cards)

    def is_bombish(self):
        return self.type in (NORMALBOMB, FLUSHBOMB, JOKERBOMB)

    def bomb_tier(self):
        if self.type == JOKERBOMB:
            return _ROCKET_TIER
        if self.type == FLUSHBOMB:
            return _SFLUSH_TIER
        return _BOMB_TIER[self.size]

    def __repr__(self):
        from .encoder import RANK_CHARS, CARD_INT_TO_STR, PLAY_TYPES
        return "%s[%s](%s)" % (
            PLAY_TYPES[self.type],
            RANK_CHARS[self.key_rank] if self.key_rank is not None else "-",
            ",".join(CARD_INT_TO_STR[c] for c in self.cards))


PASS_MOVE = Move(PASS, 0, 0, [])


def beats(move: Move, lead: Optional[Move], level: int) -> bool:
    """Whether `move` beats `lead` (lead None/pass means leading)."""
    if move.type == PASS:
        return False
    if lead is None or lead.type == PASS:
        return True
    if move.is_bombish():
        if not lead.is_bombish():
            return True
        if move.bomb_tier() != lead.bomb_tier():
            return move.bomb_tier() > lead.bomb_tier()
        return move.order_key > lead.order_key
    if lead.is_bombish():
        return False
    if move.type != lead.type or move.size != lead.size:
        return False
    return move.order_key > lead.order_key


class HandIndex:
    """Hand index splitting natural cards from wildcards.

    `cards` is a list of card ints or a 54-length count vector.
    """

    def __init__(self, cards, level):
        self.level = level
        if len(cards) == 54:
            flat = []
            for i, n in enumerate(cards):
                flat += [i] * int(n)
            cards = flat
        self.wilds = [c for c in cards if is_wildcard(c, level)]
        self.naturals = [c for c in cards if not is_wildcard(c, level)]
        self.cnt = [0] * 15
        self.by_rank = [[] for _ in range(15)]
        self.by_suit_rank = {}
        for c in self.naturals:
            r = card_rank(c)
            self.cnt[r] += 1
            self.by_rank[r].append(c)
            s = card_suit(c)
            if s >= 0:
                self.by_suit_rank.setdefault((s, r), []).append(c)
        self.w = len(self.wilds)


def _uniq_combos(items, k):
    """Unique k-card combinations from a multiset (dedup by card-id multiset)."""
    items = sorted(items)
    seen = set()
    out = []
    for c in combinations(items, k):
        if c not in seen:
            seen.add(c)
            out.append(list(c))
    return out


def _seq_moves(h, wild_id, w, add):
    """Straights / straight flushes / tubes / plates by declared sequence position.

    Level cards participate naturally; comparison uses the natural sequence endpoint.
    A fully-natural same-suit five-card run is emitted only as a straight flush;
    wildcard-containing runs may appear as both a straight and a straight flush.
    """
    def nwild(cs):
        return cs.count(wild_id)

    for seq in STRAIGHT_SEQS:
        top = seq[-1]
        opts = []
        for r in seq:
            o = list(h.by_rank[r])
            if w > 0:
                o.append(wild_id)
            opts.append(o)
        for combo in product(*opts):
            cs = list(combo)
            if nwild(cs) > w:
                continue
            if nwild(cs) == 0 and len(set(card_suit(c) for c in cs)) == 1:
                continue
            add(STRAIGHT, top, top, cs)
        for s in range(4):
            opts = []
            for r in seq:
                o = list(h.by_suit_rank.get((s, r), []))
                if w > 0:
                    o.append(wild_id)
                opts.append(o)
            for combo in product(*opts):
                cs = list(combo)
                if nwild(cs) > w:
                    continue
                add(FLUSHBOMB, top, top, cs)
    for seq in TUBE_SEQS:
        top = seq[-1]
        opts = [_uniq_combos(h.by_rank[r] + h.wilds, 2) for r in seq]
        if any(not o for o in opts):
            continue
        for combo in product(*opts):
            cs = [c for pair in combo for c in pair]
            if nwild(cs) > w:
                continue
            add(TUBE, top, top, cs)
    for seq in PLATE_SEQS:
        top = seq[-1]
        opts = [_uniq_combos(h.by_rank[r] + h.wilds, 3) for r in seq]
        if any(not o for o in opts):
            continue
        for combo in product(*opts):
            cs = [c for tri in combo for c in tri]
            if nwild(cs) > w:
                continue
            add(PLATE, top, top, cs)


def gen_moves(cards, level, lead: Optional[Move] = None) -> List[Move]:
    """Enumerate legal actions.

    lead=None (leading) returns all combinations (no pass); otherwise returns
    pass plus every combination that beats the lead. Each rank's available cards
    are its natural cards plus all wildcards (declaring as that rank); k-card
    unique multiset combinations are enumerated, and sequences use a per-position
    cartesian product. Rows are deduplicated by feature signature.
    """
    h = HandIndex(cards, level)
    wild_id = level          # heart level-card id == rank index
    w = h.w
    out = []
    seen = set()

    def add(mtype, key_rank, order_key, picked):
        sig = (tuple(sorted(picked)), mtype, key_rank)
        if sig in seen:
            return
        seen.add(sig)
        out.append(Move(mtype, key_rank, order_key, picked))

    def avail(r):
        return h.by_rank[r] + h.wilds

    lv = level
    for r in range(13):
        for cid in sorted(set(avail(r))):
            add(SINGLE, r, order_of_rank(r, lv), [cid])
    for r in (13, 14):
        for cid in sorted(set(h.by_rank[r])):
            add(SINGLE, r, order_of_rank(r, lv), [cid])
    for r in range(13):
        for c in _uniq_combos(avail(r), 2):
            add(DOUBLE, r, order_of_rank(r, lv), c)
    for r in (13, 14):
        for c in _uniq_combos(h.by_rank[r], 2):
            add(DOUBLE, r, order_of_rank(r, lv), c)
    for r in range(13):
        for c in _uniq_combos(avail(r), 3):
            add(TRIPLE, r, order_of_rank(r, lv), c)
    for r in range(13):
        trips = _uniq_combos(avail(r), 3)
        if not trips:
            continue
        for p in range(15):
            if p == r:
                continue
            pairs = _uniq_combos(h.by_rank[p] if p >= 13 else avail(p), 2)
            for tc in trips:
                wt = tc.count(wild_id)
                for pc in pairs:
                    if wt + pc.count(wild_id) > w:
                        continue
                    add(FULLHOUSE, r, order_of_rank(r, lv), tc + pc)
    for r in range(13):
        av = avail(r)
        for k in range(4, min(len(av), 10) + 1):
            for c in _uniq_combos(av, k):
                add(NORMALBOMB, r, order_of_rank(r, lv), c)
    if h.cnt[13] >= 2 and h.cnt[14] >= 2:
        add(JOKERBOMB, 14, 14, h.by_rank[13][:2] + h.by_rank[14][:2])
    _seq_moves(h, wild_id, w, add)

    if lead is None or lead.type == PASS:
        return out
    return [PASS_MOVE] + [m for m in out if beats(m, lead, lv)]
