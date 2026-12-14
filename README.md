<p align="center">
  <img src="assets/logo.svg" alt="Parity" width="600">
</p>

<p align="center">
  <b>The same sentence costs up to 9.8× more tokens in some languages than in English, even on GPT-4o's tokenizer.<br>Parity adds 1,000 merges for one language on top of a frozen tokenizer and cuts the token bill of high-tax languages by a median 47%.</b>
</p>

<p align="center">
  <a href="paper/paper.pdf"><img alt="Paper" src="https://img.shields.io/badge/paper-PDF-FF5D8F"></a>
  <a href="https://colab.research.google.com/github/TheVaibhavKapoor/parity-tokenizer-language-tax/blob/main/notebooks/parity_colab_demo.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <a href="paper/PREREGISTRATION.md"><img alt="Pre-registered" src="https://img.shields.io/badge/hypotheses-pre--registered-4CC9F0"></a>
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-10162F">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3D6FB6">
  <img alt="Tests" src="https://img.shields.io/badge/tests-9%20passing-2EA043">
  <img alt="Languages" src="https://img.shields.io/badge/languages-102-FF5D8F">
</p>

<p align="center">
  <a href="assets/parity-explainer.mp4"><img src="assets/parity-explainer.jpg" width="720" alt="Watch the narrated explainer"></a><br>
  <sub>▶ <a href="assets/parity-explainer.mp4">Watch the narrated explainer (102 s)</a> · <a href="assets/parity-teaser.mp4">36-second teaser</a></sub>
</p>

---

## Use it now: plan for the language tax in your app

You can't change a hosted model's tokenizer. You can choose the model family, size your limits per language, and, if you self-host, extend the vocabulary. `parity-plan` covers the first two from the paper's measured premiums (102 languages × 4 tokenizers):

```bash
pip install "parity-tokenizer-language-tax @ git+https://github.com/TheVaibhavKapoor/parity-tokenizer-language-tax"
parity-plan cost --mix en=0.5,hi=0.3,am=0.2 --tokens 800   # tokens per request on each tokenizer, for your language mix
parity-plan budget Amharic 500                            # rescale an English-sized max_tokens / chunk size
parity-plan measure pairs.jsonl -o mine.json              # premiums on your own parallel text, then --premiums mine.json
```

A `language-tax` skill (Claude Code) and [`AGENTS.md`](AGENTS.md) (Codex and others) tell coding agents to size limits per language when they build multilingual LLM features. The premiums are measured. The cost and budget arithmetic is plain multiplication, and domain shift is real: the UDHR levels were 27% higher. [`setup/README.md`](setup/README.md) has the measured vs not-measured split.

## The problem: the tokenizer language tax

LLMs bill, budget and truncate by the token. Tokenizers are trained mostly on English, so other languages are split into many more pieces for the same content. Their speakers pay more per request, wait longer, and fit less into the context window.

This is problem **#5** in my series on 100 open problems in AI (#1 [Enough](https://github.com/TheVaibhavKapoor/enough-llm-overthinking): overthinking; #2 [Anchor](https://github.com/TheVaibhavKapoor/anchor-llm-underthinking): underthinking; #3 [Unpadded](https://github.com/TheVaibhavKapoor/unpadded-llm-length-bias): length bias; #4 [Shortlist](https://github.com/TheVaibhavKapoor/shortlist-mcp-tool-bloat): tool-definition bloat).

## What we found

We measured the same verses in **102 languages** (verse-aligned Bible translations, CC0) on four production tokenizers, then tested Parity on held-out books. The hypotheses were [pre-registered](paper/PREREGISTRATION.md).

| Tokenizer | Median premium vs English | 90th percentile | Worst |
|---|---|---|---|
| Claude (legacy, 65k) | 2.02× | 5.89× | 13.1× |
| GPT-4 `cl100k_base` (100k) | 1.91× | 5.47× | 9.2× |
| DeepSeek-V3 (129k) | 1.79× | 3.64× | 9.3× |
| GPT-4o `o200k_base` (200k) | **1.50×** | 3.31× | 9.8× |
| **`o200k_base` + 1,000 Parity merges per language** | **1.14×** | | |

* ❌ **H1, by a hair:** the median language pays **1.497×** on `o200k_base`, just under the pre-registered 1.5×. The worst pays **9.8×** (Ojibwa).
* ✅ **H2: bigger vocabularies help most languages, not the worst.** The tax fell for 95% of languages from GPT-4's tokenizer to GPT-4o's, but 29% still pay ≥ 2×. Cherokee, Coptic, Ojibwa and Syriac got slightly *worse*.
* ✅ **H3: a thousand merges cut the high tax by almost half.** For the 30 languages paying ≥ 2×, held-out tokens drop by a median **46.7%** [41.0, 52.3]. English drops by 3.5%; other low-tax languages by a median 17%. The saving tracks the tax (Spearman 0.90 over all 102 languages, 0.85 within the high-tax group).
* 🔍 **Exploratory: out of domain.** Applied to the UN Declaration of Human Rights, high-tax languages keep a 31% saving (vs 41% in domain). English keeps 0%, because its learned merges are Bible words like "saith". Learn merges from your own domain's text. Premium *levels* also shift across domains (a median 27% higher on the UDHR), even though their ranking holds.
* 🔍 **Exploratory: robustness.** Leaving the other gospels out of training changes nothing (≤ 0.8 pts). 500 train verses are enough (45.7%). A tokenizer trained only on the language does just 8–11% better than `o200k_base` + 1,000 merges, and one shared 30,000-merge extension for all 30 languages does about as well as 1,000 merges each (46.1% vs 46.7%).

<p align="center"><img src="paper/figures/fig2_reduction.png" width="640" alt="Token savings vs merges added"></p>

## Use it

```python
import parity

amharic_train = [...]                          # any text in the language (ideally your domain)
ext = parity.fit(amharic_train, k=1000)        # learn 1,000 merges on top of o200k_base
ext.count("ሰላም ለዓለም")                          # tokens with the extension
parity.premium(amharic_sentences, english_sentences)   # the language tax on your own parallel text
```

Using new tokens in a model still requires training embeddings for them, as in vocabulary-extension work such as Chinese LLaMA. Parity tells you how many tokens a language needs before you spend that training.

## Reproduce every number (CPU, ~6 minutes)

```bash
git clone https://github.com/TheVaibhavKapoor/parity-tokenizer-language-tax
cd parity-tokenizer-language-tax
pip install -r requirements.txt
python -m pytest -q tests                  # 9 tests
python scripts/run_experiments.py          # downloads the corpus (102 languages), writes results/results.json
python scripts/exploratory_udhr.py         # out-of-domain check on the UDHR (exploratory)
python scripts/exploratory_validation.py   # robustness checks: leakage, train size, dedicated BPE, shared budget (exploratory, slower)
python scripts/make_figures.py             # paper/figures/*.png and results/tables.md (every language)
```

The [Colab notebook](notebooks/parity_colab_demo.ipynb) runs on a free CPU. Pick a language, see its tax across tokenizers, and watch Parity cut it.

## Repository

```
parity/          extend.py (merge learning + encoding), tokenizers.py, data.py
scripts/         run_experiments.py, exploratory_udhr.py, exploratory_validation.py, make_figures.py
paper/           paper.md / .pdf, PREREGISTRATION.md, figures/
literature/      review of 5 key papers on tokenization fairness
results/         results.json (every language), tables.md, exploratory_udhr.json, exploratory_validation.json
notebooks/       Colab demo
video/           script and source for the explainer video
```

## Data

* [bible-corpus](https://github.com/christos-c/bible-corpus) (Christodoulopoulos & Steedman, 2015; CC0), commit `44e5fca`.
* The UDHR from [nltk_data](https://github.com/nltk/nltk_data) (`udhr2`), commit `550b662`.
* DeepSeek-V3 (MIT) and legacy Claude `tokenizer.json` files, as redistributed in litellm 1.113.4.

Everything is downloaded at run time.

## Citation

```bibtex
@misc{kapoor2026parity,
  title  = {Parity: Per-Language Merges Cut the Tokenizer Language Tax. A Pre-Registered Test on 102 Languages},
  author = {Kapoor, Vaibhav},
  year   = {2026},
  url    = {https://github.com/TheVaibhavKapoor/parity-tokenizer-language-tax}
}
```

MIT licence. Part of a series working through 100 open problems in AI, one at a time.
