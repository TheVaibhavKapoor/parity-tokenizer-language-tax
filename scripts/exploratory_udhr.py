"""EXPLORATORY (not pre-registered): does Parity transfer to a different domain?

Merges are learned on a language's Bible train split (as in H3) and applied to the
Universal Declaration of Human Rights (UDHR) in the same language. Languages are matched
by ISO 639-3 code; UDHR files shorter than 2,000 characters (stubs) are skipped. Premium = UDHR tokens / English UDHR tokens (whole document).
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from parity import tokenizers as T  # noqa: E402
from parity.data import UDHR_COMMIT, file_names, iso, load_all, udhr  # noqa: E402
from parity.extend import Extension  # noqa: E402

K = 1000
MIN_CHARS = 2000   # some udhr2 files are stubs (e.g. Cherokee: 102 characters)
LANGS = DOCS = MATCH = None


def _init():
    global LANGS, DOCS
    LANGS, _ = load_all()
    DOCS = udhr()


def run(pair):
    lang, code = pair
    tok = T.get("o200k_base")
    ext = Extension(tok.split, tok.encode, tok.n_vocab).fit(LANGS[lang]["train"], K)
    doc = DOCS[code]
    base = tok.count(doc)
    return lang, {"iso": code, "udhr_tokens": base, "udhr_tokens_ext": ext.count(doc)}


def main():
    langs, _ = load_all()
    docs = udhr()
    with ThreadPoolExecutor(8) as ex:
        codes = dict(zip(file_names(), ex.map(iso, file_names())))
    pairs = [(n[:-4], c) for n, c in codes.items() if c and n[:-4] in langs and c in docs and len(docs[c]) >= MIN_CHARS]
    # one Bible per ISO code: prefer the full Bible, then the alphabetically first name
    best = {}
    for lang, c in sorted(pairs, key=lambda p: (("-NT" in p[0]) or ("-PART" in p[0]), p[0])):
        best.setdefault(c, lang)
    pairs = [(l, c) for c, l in best.items()]
    with Pool(2, initializer=_init) as pool:
        res = dict(pool.map(run, pairs))
    eng = res["English"]["udhr_tokens"]
    R = json.load(open(ROOT / "results" / "results.json"))["languages"]
    for l, r in res.items():
        r["premium_udhr"] = r["udhr_tokens"] / eng
        r["reduction_udhr"] = 1 - r["udhr_tokens_ext"] / r["udhr_tokens"]
        r["premium_bible"] = R[l]["premium"]["o200k_base"]
        r["reduction_bible"] = R[l]["extension"]["reduction"][str(K)]
    hi = [l for l in res if res[l]["premium_bible"] >= 2]
    out = {"udhr_commit": UDHR_COMMIT, "k": K, "n_matched": len(res),
           "n_high_tax": len(hi),
           "median_reduction_high_udhr": float(np.median([res[l]["reduction_udhr"] for l in hi])) if hi else None,
           "median_reduction_high_bible": float(np.median([res[l]["reduction_bible"] for l in hi])) if hi else None,
           "english_reduction_udhr": res["English"]["reduction_udhr"],
           "premium_corr_spearman": None, "languages": res}
    a = np.array([res[l]["premium_udhr"] for l in res]); b = np.array([res[l]["premium_bible"] for l in res])
    rk = lambda v: np.argsort(np.argsort(v))  # noqa: E731
    out["premium_corr_spearman"] = float(np.corrcoef(rk(a), rk(b))[0, 1])
    (ROOT / "results" / "exploratory_udhr.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print({k: v for k, v in out.items() if k != "languages"})
    for l in sorted(hi, key=lambda l: -res[l]["premium_bible"]):
        r = res[l]
        print(f"{l:24s} {r['iso']} prem bible {r['premium_bible']:.2f} udhr {r['premium_udhr']:.2f}  red bible {r['reduction_bible']:.2f} udhr {r['reduction_udhr']:.2f}")


if __name__ == "__main__":
    main()
