"""Make the paper's figures and markdown tables from results/results.json."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
INK, SKY, PINK, GREY, GOLD = "#10162F", "#4CC9F0", "#FF5D8F", "#A3A8B8", "#F2B705"
COL = {"cl100k_base": GREY, "o200k_base": SKY, "deepseek-v3": "#7B6CF6", "claude-legacy": GOLD}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def main():
    R = json.load(open(os.path.join(RES, "results.json")))
    L = R["languages"]
    os.makedirs(FIG, exist_ok=True)
    langs = sorted(L, key=lambda l: L[l]["premium"]["o200k_base"])
    o = np.array([L[l]["premium"]["o200k_base"] for l in langs])
    c = np.array([L[l]["premium"]["cl100k_base"] for l in langs])

    # Fig 1: premium per language, o200k vs cl100k
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(langs))
    ax.vlines(x, np.minimum(o, c), np.maximum(o, c), color="#DDE1EA", lw=1)
    ax.scatter(x, c, s=9, color=GREY, label="cl100k_base (GPT-4)", zorder=3)
    ax.scatter(x, o, s=11, color=SKY, label="o200k_base (GPT-4o)", zorder=4)
    ax.axhline(1, color=INK, lw=0.8)
    ax.axhline(2, color=PINK, lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 4, 8, 16], ["0.5×", "1×", "2×", "4×", "8×", "16×"])
    ax.set_xticks([])
    ax.set_xlabel(f"{len(langs)} languages, sorted by o200k_base premium")
    ax.set_ylabel("tokens vs English, same verses")
    for i in list(range(len(langs) - 2, len(langs))):
        ax.annotate(langs[i].replace("-PART", "").replace("-NT", ""), (x[i], o[i]), xytext=(-4, 4),
                    textcoords="offset points", ha="right", fontsize=7, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("The language tax: same text, more tokens", loc="left", fontsize=11)
    fig.savefig(os.path.join(FIG, "fig1_premium.png"))
    plt.close(fig)

    # Fig 2: held-out token reduction vs K
    ks = R["ks"][1:]
    hi = [l for l in L if L[l]["premium"]["o200k_base"] >= 2]
    lo = [l for l in L if L[l]["premium"]["o200k_base"] < 1.5 and l != "English"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for group, col, lab in [(hi, PINK, f"premium ≥ 2 ({len(hi)} languages)"),
                            (lo, SKY, f"premium < 1.5 ({len(lo)} languages)")]:
        m = np.array([[L[l]["extension"]["reduction"][str(k)] for k in ks] for l in group])
        if not len(m):
            continue
        ax.fill_between(ks, np.percentile(m, 25, 0) * 100, np.percentile(m, 75, 0) * 100, color=col, alpha=0.18, lw=0)
        ax.plot(ks, np.median(m, 0) * 100, color=col, lw=2.2, marker="o", ms=4, label=lab + ", median & IQR")
    ax.plot(ks, [L["English"]["extension"]["reduction"][str(k)] * 100 for k in ks], color=INK, lw=1.8, ls="--",
            marker="s", ms=3.5, label="English")
    ax.axvline(1000, color="#DDD", lw=1, zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(ks, [f"{k:,}" for k in ks])
    ax.set_xlabel("merges added for the language (K)")
    ax.set_ylabel("held-out tokens saved (%)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Extra merges are worth more where the tax is higher", loc="left", fontsize=11)
    fig.savefig(os.path.join(FIG, "fig2_reduction.png"))
    plt.close(fig)

    # Fig 3: premium before / after K = 1000
    a = np.array([L[l]["extension"]["premium_after"]["1000"] for l in langs])
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.vlines(x, a, o, color="#F4C6D5", lw=1.2)
    ax.scatter(x, o, s=10, color=SKY, label="o200k_base", zorder=3)
    ax.scatter(x, a, s=10, color=PINK, label="o200k_base + 1,000 Parity merges", zorder=4)
    ax.axhline(1, color=INK, lw=0.8)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 4, 8], ["0.5×", "1×", "2×", "4×", "8×"])
    ax.set_xticks([])
    ax.set_xlabel("languages, sorted by o200k_base premium")
    ax.set_ylabel("tokens vs English (unextended)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Premium before and after 1,000 extra merges", loc="left", fontsize=11)
    fig.savefig(os.path.join(FIG, "fig3_before_after.png"))
    plt.close(fig)

    # Tables
    T = ["| Language | Test verses | cl100k | o200k | DeepSeek-V3 | Claude (legacy) | o200k + 1k merges | K to parity |",
         "|---|---|---|---|---|---|---|---|"]
    for l in sorted(L, key=lambda l: -L[l]["premium"]["o200k_base"]):
        p = L[l]["premium"]
        e = L[l]["extension"]
        T.append(f"| {l} | {L[l]['n_test']} | {p['cl100k_base']:.2f} | {p['o200k_base']:.2f} | {p['deepseek-v3']:.2f} | "
                 f"{p['claude-legacy']:.2f} | {e['premium_after']['1000']:.2f} | {e['k_to_parity'] if e['k_to_parity'] is not None else '>10,000'} |")
    S = ["| Tokenizer | Median premium | 90th percentile | Max |", "|---|---|---|---|"]
    for n, s in R["summary"].items():
        S.append(f"| {n} | {s['median']:.2f} | {s['p90']:.2f} | {s['max']:.2f} |")
    open(os.path.join(RES, "tables.md"), "w").write("## Summary\n\n" + "\n".join(S) + "\n\n## Every language\n\n" + "\n".join(T) + "\n")
    print("\n".join(S))


if __name__ == "__main__":
    main()
