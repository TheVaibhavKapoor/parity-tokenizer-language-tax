import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parity.extend import Extension, learn_merges  # noqa: E402

split = lambda t: re.findall(r" ?\w+|[^\w\s]+|\s+", t)  # noqa: E731
encode = lambda p: [ord(c) for c in p]                  # noqa: E731  (a 'byte' base tokenizer)
BASE = 0x110000


def test_learns_most_frequent_pair_first():
    # pre-tokens "ab", " ab", " ab", " cd": (a, b) occurs 3 times, (" ", a) twice, the rest once
    m = learn_merges(["ab ab ab cd"], split, encode, 2, BASE)
    assert m[0] == (ord("a"), ord("b"))
    assert m[1] == (ord(" "), BASE)          # then " " + the new "ab" token (2 occurrences)


def test_merges_reduce_count_and_never_increase():
    text = ["the cat sat on the mat with the hat"] * 5
    e = Extension(split, encode, BASE).fit(text, 50)
    base = sum(len(encode(p)) for p in split(text[0]))
    assert e.count(text[0]) < base
    for k in [0, 1, 5, 20]:
        assert e.truncated(k).count(text[0]) <= base


def test_prefix_monotone():
    text = ["abracadabra alakazam abracadabra"] * 3
    e = Extension(split, encode, BASE).fit(text, 30)
    counts = [e.truncated(k).count(text[0]) for k in range(len(e.merges) + 1)]
    assert all(a >= b for a, b in zip(counts, counts[1:]))
    assert counts[-1] == e.count(text[0])


def test_merges_stay_inside_pretokens():
    e = Extension(split, encode, BASE).fit(["ab ab ab"] * 4, 100)
    # 'ab' and ' ab' can become single tokens, but never across the space boundary of pre-tokens
    assert e.count("ab ab") == 2


def test_stops_when_nothing_repeats():
    assert learn_merges(["xyz"], split, encode, 10, BASE) == []
