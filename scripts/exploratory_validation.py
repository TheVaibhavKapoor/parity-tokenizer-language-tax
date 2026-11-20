"""EXPLORATORY (not pre-registered; added in a validation pass after peer review).

Checks on the H3 result, for the 30 high-tax languages (o200k premium >= 2) and English:

1. Merge exhaustion: languages whose train text runs out of repeated pairs before K = 10,000.
2. Correlations behind the "saving tracks the tax" claim, with and without English.
3. Train-size ablation: merges learned from 500 / 1,000 / 3,000 random train verses (K = 1,000).
4. Leakage check: merges learned without Matthew and Luke, the gospels closest to Mark (K = 1,000).
5. Dedicated-tokenizer reference: a byte-level BPE trained only on the language's train text,
   at 8k and 32k vocabulary entries (HF `tokenizers`).
6. Equal-budget global extension: 30,000 merges learned jointly on the pooled train text of all
   30 languages (frequency-weighted, as a shared vocabulary extension would be), against
   1,000 merges per language. Same total budget.
7. Level stability of premiums across domains (UDHR vs Bible), not just rank stability.
"""
from __future__ import annotations

import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from parity import tokenizers as T  # noqa: E402
from parity.data import book, load_all  # noqa: E402
from parity.extend import Extension  # noqa: E402

K = 1000
SIZES = (500, 1000, 3000)
LANGS = None


def _init():
    global LANGS
    LANGS, _ = load_all()


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def per_language(lang):
    d = LANGS[lang]
    tok = T.get("o200k_base")
    test = [d["verses"][i] for i in d["test_ids"]]
    base = sum(tok.count(t) for t in test)
    fit = lambda texts: Extension(tok.split, tok.encode, tok.n_vocab).fit(texts, K)  # noqa: E731
    red = lambda e: 1 - sum(e.count(t) for t in test) / base  # noqa: E731
    out = {"base_tokens": base, "train_verses": len(d["train"]), "size_ablation": {}}
    rng = random.Random(f"parity-{lang}")
    for n in SIZES:
        if n < len(d["train"]):
            out["size_ablation"][str(n)] = red(fit(rng.sample(d["train"], n)))
    no_mt_lk = [t for i, t in d["verses"].items()
                if book(i) not in ("b.MAR", "b.ROM", "b.MAT", "b.LUK")]
    out["no_matthew_luke"] = {"train_verses": len(no_mt_lk), "reduction": red(fit(no_mt_lk))}

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    out["dedicated_bpe_tokens"] = {}
    for v in (8000, 32000):
        hf = Tokenizer(models.BPE())
        hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        hf.decoder = decoders.ByteLevel()
        tr = trainers.BpeTrainer(vocab_size=v, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                 show_progress=False)
        hf.train_from_iterator(d["train"], tr)
        out["dedicated_bpe_tokens"][str(v)] = {
            "learned_vocab": hf.get_vocab_size(),
            "tokens": int(sum(len(e.ids) for e in hf.encode_batch(test)))}
    return lang, out


def main():
    R = json.load(open(ROOT / "results" / "results.json"))
    L = R["languages"]
    langs = sorted(L)
    prem = np.array([L[l]["premium"]["o200k_base"] for l in langs])
    red1k = np.array([L[l]["extension"]["reduction"]["1000"] for l in langs])
    high = [l for l in langs if L[l]["premium"]["o200k_base"] >= 2]
    res = {"k": K, "n_high_tax": len(high)}

    # 1. merge exhaustion
    short = {l: L[l]["extension"]["merges_learned"] for l in langs if L[l]["extension"]["merges_learned"] < 10000}
    res["merge_exhaustion"] = {"n_languages_below_10000": len(short), "merges_learned": short,
                               "n_below_3000": sum(v < 3000 for v in short.values()),
                               "n_below_1000": sum(v < 1000 for v in short.values()),
                               "zero_train_verses": [l for l in langs if L[l]["extension"]["train_verses"] == 0]}
    # 2. correlations
    noeng = np.array([l != "English" for l in langs])
    hm = np.array([l in high for l in langs])
    res["spearman_premium_vs_saving_k1000"] = {"all_102": spearman(prem, red1k),
                                               "without_english": spearman(prem[noeng], red1k[noeng]),
                                               "high_tax_only": spearman(prem[hm], red1k[hm])}
    # 7. UDHR level stability
    U = json.load(open(ROOT / "results" / "exploratory_udhr.json"))["languages"]
    ratio = np.array([u["premium_udhr"] / u["premium_bible"] for u in U.values()])
    res["udhr_vs_bible_premium_ratio"] = {"n": len(ratio), "median": float(np.median(ratio)),
                                          "q10": float(np.percentile(ratio, 10)),
                                          "q90": float(np.percentile(ratio, 90)),
                                          "share_within_20pct": float(np.mean(np.abs(ratio - 1) <= 0.2))}

    # 3-5. per-language refits
    todo = high + ["English"]
    with Pool(2, initializer=_init) as pool:
        per = dict(pool.map(per_language, todo))
    eng_test = L["English"]["english_tokens"]["o200k_base"]
    for l, p in per.items():
        p["reduction_k1000_main"] = L[l]["extension"]["reduction"]["1000"]
        p["tokens_k1000_main"] = L[l]["extension"]["test_tokens"]["1000"]
        for v, d in p["dedicated_bpe_tokens"].items():
            d["vs_o200k_plus_1000"] = d["tokens"] / p["tokens_k1000_main"]
            d["premium_vs_english_o200k"] = d["tokens"] / eng_test if l != "English" else None
    res["per_language"] = per
    hi = [per[l] for l in high]
    res["summary_high_tax"] = {
        "median_reduction_main": float(np.median([p["reduction_k1000_main"] for p in hi])),
        "median_reduction_no_matthew_luke": float(np.median([p["no_matthew_luke"]["reduction"] for p in hi])),
        "max_abs_change_no_matthew_luke_pts": float(max(abs(p["no_matthew_luke"]["reduction"] - p["reduction_k1000_main"])
                                                        for p in hi) * 100),
        "size_ablation_median": {n: float(np.median([p["size_ablation"][n] for p in hi if n in p["size_ablation"]]))
                                 for n in map(str, SIZES)},
        "size_ablation_n": {n: sum(n in p["size_ablation"] for p in hi) for n in map(str, SIZES)},
        "dedicated_bpe_median_ratio_vs_o200k_plus_1000": {
            v: float(np.median([p["dedicated_bpe_tokens"][v]["vs_o200k_plus_1000"] for p in hi])) for v in ("8000", "32000")},
    }

    # 6. equal-budget global extension
    langs_all, _ = load_all()
    tok = T.get("o200k_base")
    pooled = [t for l in high for t in langs_all[l]["train"]]
    joint = Extension(tok.split, tok.encode, tok.n_vocab).fit(pooled, K * len(high))
    g = {}
    for l in high:
        test = [langs_all[l]["verses"][i] for i in langs_all[l]["test_ids"]]
        g[l] = 1 - sum(joint.count(t) for t in test) / per[l]["base_tokens"]
    res["global_budget"] = {"merges": len(joint.merges), "reduction": g,
                            "median_reduction": float(np.median(list(g.values()))),
                            "median_reduction_per_language_1000": res["summary_high_tax"]["median_reduction_main"],
                            "n_languages_better_per_language": int(sum(per[l]["reduction_k1000_main"] > g[l] for l in high))}
    (ROOT / "results" / "exploratory_validation.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "per_language"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
