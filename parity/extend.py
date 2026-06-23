"""Extend a frozen BPE tokenizer for one language by learning extra merges on top of it.

The base tokenizer is untouched: we run it, then apply new merges (learned from the
language's own text) inside each pre-token.  New token ids start after the base vocabulary.
"""
from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Callable, Iterable, Sequence

Encode = Callable[[str], list[int]]       # pre-token text -> base token ids
Split = Callable[[str], list[str]]        # text -> pre-tokens


def _word_counts(texts: Iterable[str], split: Split, encode: Encode) -> dict[tuple[int, ...], int]:
    pre = Counter(p for t in texts for p in split(t))
    words: Counter = Counter()
    for p, c in pre.items():
        words[tuple(encode(p))] += c
    return dict(words)


def learn_merges(texts: Iterable[str], split: Split, encode: Encode, k: int, first_id: int):
    """Learn up to k merges (pairs of ids) on top of the base tokenization.

    Merge i creates token id first_id + i.  Ties go to the pair seen first in the data.
    Stops early when no pair occurs at least twice.
    """
    wc = _word_counts(texts, split, encode)
    words = [list(w) for w in wc]
    freqs = list(wc.values())
    counts: Counter = Counter()
    first_seen: dict[tuple[int, int], int] = {}
    where: dict[tuple[int, int], set[int]] = defaultdict(set)
    for wi, (w, f) in enumerate(zip(words, freqs)):
        for p in zip(w, w[1:]):
            counts[p] += f
            where[p].add(wi)
            first_seen.setdefault(p, len(first_seen))
    heap = [(-c, first_seen[p], p) for p, c in counts.items()]
    heapq.heapify(heap)
    merges: list[tuple[int, int]] = []
    nid = first_id
    while heap and len(merges) < k:
        negc, _, pair = heapq.heappop(heap)
        if counts.get(pair, 0) != -negc:
            continue                      # stale heap entry
        if -negc < 2:
            break
        merges.append(pair)
        touched = where.pop(pair, set())
        counts.pop(pair, None)
        changed: set[tuple[int, int]] = set()
        for wi in touched:
            w, f = words[wi], freqs[wi]
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == pair[0] and w[i + 1] == pair[1]:
                    out.append(nid)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            for p in zip(w, w[1:]):
                if p != pair:
                    counts[p] -= f
                    changed.add(p)
            for p in zip(out, out[1:]):
                counts[p] += f
                where[p].add(wi)
                first_seen.setdefault(p, len(first_seen))
                changed.add(p)
            words[wi] = out
        for p in changed:
            if counts.get(p, 0) > 0:
                heapq.heappush(heap, (-counts[p], first_seen[p], p))
        nid += 1
    return merges


class Extension:
    """A base tokenizer plus K learned merges for one language."""

    def __init__(self, split: Split, encode: Encode, base_vocab: int):
        self.split, self.encode, self.base_vocab = split, encode, base_vocab
        self.merges: list[tuple[int, int]] = []
        self.rank: dict[tuple[int, int], int] = {}
        self._cache: dict[str, int] = {}

    def fit(self, texts: Sequence[str], k: int) -> "Extension":
        self.merges = learn_merges(texts, self.split, self.encode, k, self.base_vocab)
        self.rank = {p: i for i, p in enumerate(self.merges)}
        self._cache = {}
        return self

    def truncated(self, k: int) -> "Extension":
        """The same extension with only its first k merges (merges are learned greedily, so prefixes are valid)."""
        e = Extension(self.split, self.encode, self.base_vocab)
        e.merges = self.merges[:k]
        e.rank = {p: i for i, p in enumerate(e.merges)}
        return e

    def _apply(self, ids: list[int]) -> list[int]:
        if not self.rank:
            return ids
        while len(ids) > 1:
            best, bi = None, -1
            for i, p in enumerate(zip(ids, ids[1:])):
                r = self.rank.get(p)
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                break
            new = self.base_vocab + best
            out, i = [], 0
            pair = self.merges[best]
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                    out.append(new)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def count(self, text: str) -> int:
        n = 0
        for p in self.split(text):
            c = self._cache.get(p)
            if c is None:
                c = len(self._apply(list(self.encode(p))))
                self._cache[p] = c
            n += c
        return n
