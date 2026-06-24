"""Run the pre-registered analysis (H1-H3) and write results/results.json.

Env: PARITY_B (bootstrap resamples, default 1000), PARITY_PROCS (worker processes, default 3).
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from parity.data import SOURCE_COMMIT, TEST_BOOKS, load_all  # noqa: E402
from parity import tokenizers as T  # noqa: E402
from parity.extend import Extension  # noqa: E402

B = int(os.environ.get("PARITY_B", 1000))
PROCS = int(os.environ.get("PARITY_PROCS", 3))
KS = [0, 100, 300, 1000, 3000, 10000]
BASE = "o200k_base"
RNG = np.random.default_rng(20260805)

LANGS = ENG = None


def _init():
    global LANGS, ENG
    LANGS, ENG = load_all()


def per_verse(lang):
    d = LANGS[lang]
    out = {}
    for name in T.NAMES:
        tok = T.get(name)
        out[name] = [tok.count(d["verses"][i]) for i in d["test_ids"]]
    return lang, out


def extend(lang):
    d = LANGS[lang]
    tok = T.get(BASE)
    ext = Extension(tok.split, tok.encode, tok.n_vocab).fit(d["train"], max(KS))
    test = [d["verses"][i] for i in d["test_ids"]]
    counts = {}
    for k in KS:
        e = ext.truncated(k)
        counts[k] = int(sum(e.count(t) for t in test))
    return lang, {"merges_learned": len(ext.merges), "test_tokens": counts,
                  "train_verses": len(d["train"])}


def boot_ratio(a, b, idx):
    return (a[idx].sum(1) / b[idx].sum(1))


def main():
    t0 = time.time()
    _init()
    langs = sorted(LANGS)
    with Pool(PROCS, initializer=_init) as pool:
        pv = dict(pool.map(per_verse, langs))
        ex = dict(pool.map(extend, langs))
    res = {"source_commit": SOURCE_COMMIT, "test_books": TEST_BOOKS, "B": B, "ks": KS, "base": BASE,
           "tokenizers": T.NAMES, "n_languages": len(langs), "languages": {}}
    eng_ids = LANGS["English"]["test_ids"]
    for lang in langs:
        ids = LANGS[lang]["test_ids"]
        pos = {i: j for j, i in enumerate(eng_ids)}
        r = {"n_test": len(ids), "premium": {}, "premium_ci": {}, "test_tokens": {}, "english_tokens": {}}
        idx = RNG.integers(0, len(ids), size=(B, len(ids)))
        for name in T.NAMES:
            a = np.array(pv[lang][name])
            e = np.array(pv["English"][name])[[pos[i] for i in ids]]
            r["premium"][name] = float(a.sum() / e.sum())
            r["premium_ci"][name] = [float(x) for x in np.percentile(boot_ratio(a, e, idx), [2.5, 97.5])]
            r["test_tokens"][name] = int(a.sum())
            r["english_tokens"][name] = int(e.sum())
        x = ex[lang]
        base_tok = x["test_tokens"][0]
        r["extension"] = {
            "merges_learned": x["merges_learned"], "train_verses": x["train_verses"],
            "test_tokens": {str(k): v for k, v in x["test_tokens"].items()},
            "reduction": {str(k): 1 - v / base_tok for k, v in x["test_tokens"].items()},
            "premium_after": {str(k): v / r["english_tokens"][BASE] for k, v in x["test_tokens"].items()},
        }
        r["extension"]["k_to_parity"] = next((k for k in KS if r["extension"]["premium_after"][str(k)] <= 1.1), None)
        res["languages"][lang] = r

    L = res["languages"]
    pre = {n: np.array([L[l]["premium"][n] for l in langs]) for n in T.NAMES}
    o, c = pre["o200k_base"], pre["cl100k_base"]
    high = [l for l in langs if L[l]["premium"][BASE] >= 2]
    red = lambda ls, k: np.array([L[l]["extension"]["reduction"][str(k)] for l in ls])  # noqa: E731
    hr = red(high, 1000)
    boot_med = np.median(hr[RNG.integers(0, len(hr), size=(B, len(hr)))], axis=1) if len(hr) else np.array([np.nan])
    eng_red = L["English"]["extension"]["reduction"]["1000"]
    res["H1"] = {"median_premium": float(np.median(o)), "max_premium": float(o.max()),
                 "max_language": langs[int(o.argmax())], "supported": bool(np.median(o) >= 1.5 and o.max() >= 4)}
    res["H2"] = {"share_lower_on_o200k": float((o < c).mean()), "share_o200k_ge2": float((o >= 2).mean()),
                 "supported": bool((o < c).mean() >= 0.75 and (o >= 2).mean() >= 0.25)}
    res["H3"] = {"n_high_tax": len(high), "median_reduction_k1000": float(np.median(hr)) if len(hr) else None,
                 "median_reduction_ci": [float(x) for x in np.percentile(boot_med, [2.5, 97.5])],
                 "english_reduction_k1000": float(eng_red),
                 "supported": bool(len(hr) and np.median(hr) >= 0.20 and eng_red < 0.10)}
    res["summary"] = {n: {"median": float(np.median(pre[n])), "p90": float(np.percentile(pre[n], 90)),
                          "max": float(pre[n].max())} for n in T.NAMES}
    res["runtime_s"] = round(time.time() - t0, 1)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ["n_languages", "H1", "H2", "H3", "summary", "runtime_s"]}, indent=1))


if __name__ == "__main__":
    main()
