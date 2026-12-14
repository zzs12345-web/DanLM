# -*- coding: utf-8 -*-
"""DanLM encoder: token vocabulary, action features, and the event tokenizer.

Feature layout (134-dim) = [ hand 54 | action 80 ], where the 80-dim action row is
[ card-count 54 | play-type one-hot 11 | key-rank one-hot 15 ]. Pass and joker bomb
have an all-zero rank suffix.

Token stream = [level_rank], then per event [player, play_type, key_rank, card_tokens...]
from a relative-seat perspective (the deciding player is always P0). Pass is
[player, <Pass>]; trick end appends <sub> or <wind> using a dynamic pass threshold;
the deciding seat's marker is appended at inference time.

Card order within a play: singles/pairs/triples/ordinary bombs by physical card id
(suit-major); full houses allocate wildcards to the triple/pair by declared role with
naturals before wildcards in each group; straights/tubes/plates/straight flushes by
declared sequence position (including ace-low A2345), wildcards filling gaps; joker
bomb carries no rank token.

Tribute: single give [86, P_receiver, P_giver, card]; double give [86, 88, P_giver, card];
return [87, P_receiver, P_giver, card]; anti-tribute uses self-directed sentinel records
(card = -1 mapped to the big-joker card token) with no return.
"""

from __future__ import annotations

import numpy as np

# ---------------- Token vocabulary ----------------
TOKEN_ID_TO_STR = [
    "<pad>", "<P0>", "<P1>", "<P2>", "<P3>",
    "H2", "H3", "H4", "H5", "H6", "H7", "H8", "H9", "HT", "HJ", "HQ", "HK", "HA",
    "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "ST", "SJ", "SQ", "SK", "SA",
    "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "CT", "CJ", "CQ", "CK", "CA",
    "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "DT", "DJ", "DQ", "DK", "DA",
    "SB", "HR",
    "<Pass>", "<Single>", "<Double>", "<Triple>", "<Fullhouse>", "<Tube>",
    "<Plate>", "<Straight>", "<Normalbomb>", "<Flushbomb>", "<Jokerbomb>",
    "<Finished>",
    "<2>", "<3>", "<4>", "<5>", "<6>", "<7>", "<8>", "<9>", "<T>", "<J>",
    "<Q>", "<K>", "<A>", "<SB>", "<HR>",
    "<tri_give>", "<tri_back>", "<tri_oppo>", "<sub>", "<wind>",
]
assert len(TOKEN_ID_TO_STR) == 91

CARD_INT_TO_STR = TOKEN_ID_TO_STR[5:59]
CARD_STR_TO_INT = {s: i for i, s in enumerate(CARD_INT_TO_STR)}

PAD, PLAYER_OFFSET, CARD_OFFSET, PTYPE_OFFSET = 0, 1, 5, 59
PTYPE_FINISHED, RANK_OFFSET = 70, 71
TRI_GIVE, TRI_BACK, TRI_OPPO, FLAG_SUB, FLAG_WIND = 86, 87, 88, 89, 90
VOCAB_SIZE, MAX_SEQ = 91, 1280

PLAY_TYPES = ["pass", "single", "double", "triple", "fullhouse", "tube",
              "plate", "straight", "normalbomb", "flushbomb", "jokerbomb"]
PLAY_TYPE_TO_IDX = {t: i for i, t in enumerate(PLAY_TYPES)}
NUM_PLAYERS = 4
TEAM_PAIRS = [(0, 2), (1, 3)]

RANK_CHARS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A", "SB", "HR"]

# Consecutive rank sequences (A wraps to 2). Single source shared with combos.
STRAIGHT_SEQS = [[12, 0, 1, 2, 3]] + [[i, i + 1, i + 2, i + 3, i + 4] for i in range(9)]
TUBE_SEQS = [[12, 0, 1]] + [[i, i + 1, i + 2] for i in range(11)]
PLATE_SEQS = [[12, 0]] + [[i, i + 1] for i in range(12)]


# ---------------- Card utilities ----------------
def card_rank(c: int) -> int:
    return 13 if c == 52 else (14 if c == 53 else c % 13)


def card_suit(c: int) -> int:
    return -1 if c >= 52 else c // 13


def is_wildcard(c: int, level: int) -> bool:
    """The heart level card is the wildcard. `level` is a rank index ('2' = 0)."""
    return c < 52 and card_suit(c) == 0 and card_rank(c) == level


def order_cards(cards) -> list:
    """Ascending physical card id (suit-major H<S<C<D, then rank; jokers last)."""
    return sorted(cards)


def order_of_rank(r: int, level: int) -> int:
    if r >= 13:
        return r
    if r == level:
        return 12
    return r if r < level else r - 1


def order_play_cards(cards, ptype, key_rank, level):
    """Card order within a play for the token stream (see module docstring)."""
    if ptype == 4:
        wilds = [c for c in cards if is_wildcard(c, level)]
        nat_key = sorted(c for c in cards
                         if not is_wildcard(c, level) and card_rank(c) == key_rank)
        nat_other = sorted(c for c in cards
                           if not is_wildcard(c, level) and card_rank(c) != key_rank)
        n_wild_trip = max(0, 3 - len(nat_key))
        trip = nat_key + wilds[:n_wild_trip]
        pair = nat_other + wilds[n_wild_trip:]
        return trip + pair
    if ptype in (5, 6, 7, 9):
        seqs = {5: TUBE_SEQS, 6: PLATE_SEQS, 7: STRAIGHT_SEQS, 9: STRAIGHT_SEQS}[ptype]
        gsize = {5: 2, 6: 3, 7: 1, 9: 1}[ptype]
        seq = next((s for s in seqs if s[-1] == key_rank), None)
        if seq is None:
            return order_cards(cards)
        naturals = [c for c in cards if not is_wildcard(c, level)]
        wilds = order_cards([c for c in cards if is_wildcard(c, level)])
        byrank = {}
        for c in naturals:
            byrank.setdefault(card_rank(c), []).append(c)
        for r in byrank:
            byrank[r].sort()
        wi = 0
        out = []
        for r in seq:
            nat = byrank.get(r, [])
            out.extend(nat)
            for _ in range(max(0, gsize - len(nat))):
                if wi < len(wilds):
                    out.append(wilds[wi]); wi += 1
        out.extend(wilds[wi:])
        return out
    return order_cards(cards)


# ---------------- Features (80-dim action row + 134 concat) ----------------
FEAT_DIM = 80


def card2array(cards) -> np.ndarray:
    arr = np.zeros(54, dtype=np.float32)
    for c in cards:
        arr[c] += 1.0
    return arr


def play_to_feat(cards, ptype: int, key_rank: int) -> np.ndarray:
    """80-dim action row. Pass and joker bomb have an all-zero rank suffix."""
    f = np.zeros(FEAT_DIM, dtype=np.float32)
    for c in cards:
        f[c] += 1.0
    f[54 + ptype] = 1.0
    if ptype != 0 and ptype != 10:
        f[65 + key_rank] = 1.0
    return f


def decision_feats(cands, hand54, pass_included: bool = True) -> np.ndarray:
    """Candidate list -> [A, 134] = [hand54 | action80].

    cands: [(cards, ptype, key_rank), ...]; the pass row is encoded automatically.
    """
    hand = np.asarray(hand54, dtype=np.float32)
    rows = [np.concatenate([hand, play_to_feat([], 0, None)])
            for _ in range(1 if pass_included else 0)]
    for (cards, ptype, key) in cands:
        a = play_to_feat(cards, ptype, key)
        rows.append(np.concatenate([hand, a]))
    return np.stack(rows) if rows else np.zeros((0, 134), dtype=np.float32)


# ---------------- Tokenizer ----------------
class DanTokenizer:
    """Event stream -> token sequence. The agent maintains its own event buffer.

    level: rank index ('2' = 0). my_seat: the agent's seat (relative perspective).
    """

    def __init__(self, level: int, my_seat: int):
        self.level = level
        self.my_seat = my_seat
        self.toks = [RANK_OFFSET + level]
        self._pass_streak = 0
        self.rest = [27, 27, 27, 27]
        self.max_player = None
        self.finished = set()

    def _emit_play(self, ptype, key_rank, cards):
        self.toks.append(PTYPE_OFFSET + ptype)
        if ptype != 0 and ptype != 10:   # joker bomb has no rank token
            self.toks.append(RANK_OFFSET + key_rank)
        for c in order_play_cards(cards, ptype, key_rank, self.level):
            self.toks.append(CARD_OFFSET + c)

    def observe_play(self, seat: int, cards, ptype: int, key_rank: int, rest=None):
        """One play (pass: cards=[], ptype=0). `rest` = post-action remaining counts.

        Going out (rest[seat]==0) appends [P_seat, <Finished>]. The trick-end pass
        threshold is alive_count - (max_player_alive ? 1 : 0); on reaching it, append
        <wind> if the max player has gone out, else <sub>.
        """
        seat = seat % 4
        rel = (seat - self.my_seat) % 4
        self.toks.append(PLAYER_OFFSET + rel)
        self._emit_play(ptype, key_rank, cards)
        if rest is not None:
            self.rest = [int(r) for r in rest]
        if ptype == 0:
            self._pass_streak += 1
            active = sum(1 for r in self.rest if r > 0)
            max_active = self.max_player is not None and self.rest[self.max_player] > 0
            threshold = active - (1 if max_active else 0)
            if self._pass_streak >= max(threshold, 1):
                if self.max_player is not None and self.rest[self.max_player] == 0:
                    self.toks.append(FLAG_WIND)
                else:
                    self.toks.append(FLAG_SUB)
                self._pass_streak = 0
        else:
            self._pass_streak = 0
            self.max_player = seat
            if rest is not None and self.rest[seat] == 0 and seat not in self.finished:
                self.finished.add(seat)
                self.toks.append(PLAYER_OFFSET + rel)
                self.toks.append(PTYPE_FINISHED)

    def observe_tribute(self, records, anti=False):
        """Tribute / return-tribute tokens (single / double / anti-tribute).

        records = [(giver, receiver, card), ...], relative seats (seat - my_seat) % 4.
        Double give [86, 88, P_giver, card]; single give [86, P_receiver, P_giver, card];
        return [87, P_receiver, P_giver, card]. Anti-tribute uses self-directed sentinel
        records (card = -1 -> big-joker token), with no return.
        """
        if anti or any(c == -1 for (_, _, c) in records):
            for (giver, receiver, card) in records:
                grel = (giver - self.my_seat) % 4
                rrel = (receiver - self.my_seat) % 4
                self.toks.append(TRI_GIVE)
                self.toks.append(PLAYER_OFFSET + rrel)
                self.toks.append(PLAYER_OFFSET + grel)
                self.toks.append(CARD_OFFSET + (53 if card == -1 else card))
            return
        n = len(records) // 2   # number of gives (1 = single, 2 = double)
        for i, (giver, receiver, card) in enumerate(records):
            grel = (giver - self.my_seat) % 4
            rrel = (receiver - self.my_seat) % 4
            if i < n:
                self.toks.append(TRI_GIVE)
                if n >= 2:
                    self.toks.append(TRI_OPPO)
                    self.toks.append(PLAYER_OFFSET + grel)
                else:
                    self.toks.append(PLAYER_OFFSET + rrel)
                    self.toks.append(PLAYER_OFFSET + grel)
                self.toks.append(CARD_OFFSET + card)
            else:
                self.toks.append(TRI_BACK)
                self.toks.append(PLAYER_OFFSET + rrel)
                self.toks.append(PLAYER_OFFSET + grel)
                self.toks.append(CARD_OFFSET + card)

    def decision_tokens(self) -> list:
        """Event stream + [P0] for select_play (relative perspective)."""
        return self.toks + [PLAYER_OFFSET + 0]

    def reset(self, level: int, my_seat: int):
        self.level, self.my_seat = level, my_seat
        self.toks = [RANK_OFFSET + level]
        self._pass_streak = 0
        self.rest = [27, 27, 27, 27]
        self.max_player = None
        self.finished = set()
