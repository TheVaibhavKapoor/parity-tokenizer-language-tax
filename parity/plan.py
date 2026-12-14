"""Plan around the language tax: cost, context and per-language budgets for your traffic.

You usually cannot change a hosted model's tokenizer, but you control three things:
which model family you buy, how you size budgets, and (if you self-host) the vocabulary.

    parity-plan languages                                   # the 102 measured languages
    parity-plan cost --mix English=0.5,Hindi=0.3,Amharic=0.2 --tokens 800
    parity-plan budget Amharic 500                          # an English-sized limit, rescaled
    parity-plan measure pairs.jsonl -o my_premiums.json     # premiums on YOUR parallel text

The built-in premiums come from the paper (held-out Bible books, 102 languages). On the
UN Declaration of Human Rights the levels were a median 27% higher while the ranking held,
so measure your own domain when the numbers matter.
"""
from __future__ import annotations

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

TOKENIZERS = ["o200k_base", "cl100k_base", "deepseek-v3", "claude-legacy"]
USED_BY = {"o200k_base": "GPT-4o, GPT-4.1, o-series",
           "cl100k_base": "GPT-4, GPT-3.5",
           "deepseek-v3": "DeepSeek-V3 / R1",
           "claude-legacy": "older Claude models (proxy only: current Claude tokenizers are not public)"}
ALIASES = {"en": "English", "ar": "Arabic", "zh": "Chinese", "fr": "French", "de": "German",
           "hi": "Hindi", "ja": "Japanese", "ko": "Korean", "ru": "Russian", "es": "Spanish",
           "pt": "Portuguese", "it": "Italian", "nl": "Dutch", "pl": "Polish", "tr": "Turkish",
           "vi": "Vietnamese", "th": "Thai", "id": "Indonesian", "fa": "Farsi", "he": "Hebrew",
           "el": "Greek", "uk": "Ukranian-NT", "cs": "Czech", "ro": "Romanian", "hu": "Hungarian",
           "sv": "Swedish", "da": "Danish", "no": "Norwegian", "fi": "Finnish", "bg": "Bulgarian",
           "hr": "Croatian", "sr": "Serbian", "sk": "Slovak", "sl": "Slovene", "am": "Amharic",
           "my": "Burmese", "te": "Telugu", "kn": "Kannada", "ml": "Malayalam",
           "mr": "Marathi", "gu": "Gujarati-NT", "ne": "Nepali", "tl": "Tagalog", "so": "Somali",
           "xh": "Xhosa", "zu": "Zulu-NT", "sn": "Shona", "mg": "Malagasy", "af": "Afrikaans",
           "sq": "Albanian", "hy": "Armenian-PART", "eu": "Basque-NT", "is": "Icelandic",
           "lt": "Lithuanian", "lv": "Latvian-NT", "et": "Estonian-PART", "ht": "Creole",
           "wo": "Wolof-NT", "ee": "Ewe-NT", "mi": "Maori", "la": "Latin", "eo": "Esperanto"}


@lru_cache(maxsize=1)
def table() -> dict:
    return json.loads((Path(__file__).parent / "premiums.json").read_text())["languages"]


def lookup(lang: str, premiums: dict | None = None) -> tuple[str, dict]:
    """Find a language by name, two-letter code or the corpus's three-letter code."""
    tab = premiums or table()
    key = lang.strip()
    if key in tab:
        return key, tab[key]
    if key.lower() in ALIASES and ALIASES[key.lower()]:
        name = ALIASES[key.lower()]
        if name in tab:
            return name, tab[name]
    low = key.lower()
    for name, v in tab.items():
        base = re.sub(r"-(NT|PART|WEB|SIL).*$", "", name).lower()
        if low in (name.lower(), base) or low == (v.get("iso") or "").lower():
            return name, v
    raise KeyError(f"no premium for '{lang}'; run `parity-plan languages`, or measure it with `parity-plan measure`")


def parse_mix(s: str) -> dict[str, float]:
    mix = {}
    for part in s.split(","):
        k, _, v = part.partition("=")
        mix[k.strip()] = float(v) if v else 1.0
    total = sum(mix.values())
    return {k: v / total for k, v in mix.items()}


def cost(mix: dict[str, float], tokens: float, premiums: dict | None = None) -> list[dict]:
    """Expected tokens per request on each tokenizer, for a request that is ``tokens`` long in English."""
    rows = []
    for tok in TOKENIZERS:
        per_lang, avail = {}, True
        for lang, share in mix.items():
            name, v = lookup(lang, premiums)
            p = v["premium"].get(tok)
            if p is None:
                avail = False
                break
            per_lang[name] = round(tokens * p)
        if not avail:
            continue
        exp = sum(share * per_lang[lookup(l, premiums)[0]] for l, share in mix.items())
        rows.append({"tokenizer": tok, "used_by": USED_BY.get(tok, ""), "tokens_per_request": round(exp),
                     "vs_all_english": round(exp / tokens, 2), "per_language": per_lang})
    return sorted(rows, key=lambda r: r["tokens_per_request"])


def budget(lang: str, english_tokens: int, tokenizer: str = "o200k_base", premiums: dict | None = None) -> dict:
    """Rescale a limit sized for English (max_tokens, chunk size, history window) for ``lang``."""
    name, v = lookup(lang, premiums)
    p = v["premium"][tokenizer]
    return {"language": name, "tokenizer": tokenizer, "premium": p,
            "same_content_tokens": round(english_tokens * p),
            "content_fit_at_english_limit": round(1 / p, 2)}


def measure(pairs: list[dict], tokenizers=TOKENIZERS) -> dict:
    """Premiums on your own parallel text: lines of {"lang", "text", "en"}."""
    from .tokenizers import get
    out: dict = {}
    for tok in tokenizers:
        try:
            t = get(tok)
        except Exception as e:           # tokenizer files not downloadable here
            print(f"skipping {tok}: {type(e).__name__}")
            continue
        sums: dict = {}
        for r in pairs:
            a, b = sums.get(r["lang"], (0, 0))
            sums[r["lang"]] = (a + t.count(r["text"]), b + t.count(r["en"]))
        for lang, (a, b) in sums.items():
            out.setdefault(lang, {"iso": None, "premium": {}})["premium"][tok] = round(a / max(b, 1), 3)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="parity-plan", description=__doc__.split("\n\n")[0])
    ap.add_argument("--premiums", help="JSON from `parity-plan measure` to use instead of the built-in table")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("languages")
    c = sub.add_parser("cost"); c.add_argument("--mix", required=True); c.add_argument("--tokens", type=float, default=1000)
    b = sub.add_parser("budget"); b.add_argument("lang"); b.add_argument("english_tokens", type=int)
    b.add_argument("--tokenizer", default="o200k_base")
    m = sub.add_parser("measure"); m.add_argument("pairs"); m.add_argument("-o", "--out", default="premiums.json")
    a = ap.parse_args(argv)
    prem = json.loads(Path(a.premiums).read_text()) if a.premiums else None

    if a.cmd == "languages":
        for name, v in sorted((prem or table()).items(), key=lambda kv: -kv[1]["premium"].get("o200k_base", 0)):
            ps = "  ".join(f"{t}={v['premium'][t]:.2f}" for t in TOKENIZERS if t in v["premium"])
            print(f"{name:20s} {v.get('iso') or '':4s} {ps}")
    elif a.cmd == "cost":
        rows = cost(parse_mix(a.mix), a.tokens, prem)
        print(f"A request of {a.tokens:.0f} English tokens, in your language mix:\n")
        for r in rows:
            print(f"{r['tokenizer']:14s} {r['tokens_per_request']:7,d} tokens  ({r['vs_all_english']:.2f}x English)  {r['used_by']}")
            print(" " * 15 + ", ".join(f"{k} {v:,}" for k, v in r["per_language"].items()))
        print("\nMultiply by each model's price per token. Premiums are from Bible text; measure your own domain.")
    elif a.cmd == "budget":
        r = budget(a.lang, a.english_tokens, a.tokenizer, prem)
        print(f"{r['language']} on {r['tokenizer']}: premium {r['premium']:.2f}x. Content that takes "
              f"{a.english_tokens} tokens in English takes about {r['same_content_tokens']} tokens. "
              f"At the English limit, only {r['content_fit_at_english_limit']:.0%} of it fits.")
    else:
        pairs = [json.loads(l) for l in open(a.pairs) if l.strip()]
        res = measure(pairs)
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        for lang, v in res.items():
            print(lang, v["premium"])


if __name__ == "__main__":
    main()
