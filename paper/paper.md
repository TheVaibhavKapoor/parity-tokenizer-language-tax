---
title: "Parity: Per-Language Merges Cut the Tokenizer Language Tax. A Pre-Registered Test on 102 Languages"
author: "Vaibhav Kapoor"
abstract: |
  The same sentence costs more tokens in some languages than in others. Speakers of those languages pay more per request, wait longer and fit less into the context window. We measure this "language tax" on verse-aligned Bible translations in **102 languages** for four production tokenizers. We then test a cheap fix, **Parity**: keep a modern tokenizer (`o200k_base`) frozen, and add K merges learned from one language's own text. Hypotheses were pre-registered.
  **H1 narrowly fails:** on `o200k_base`, the median language needs **1.497×** as many tokens as English for the same verses, just under the pre-registered 1.5. The worst case is **9.8×** (Ojibwa). **H2 holds:** moving from GPT-4's `cl100k_base` to GPT-4o's `o200k_base` lowers the tax in 95% of languages (median 1.91× → 1.50×), but 29% of languages still pay at least 2×. A few syllabaries and historical scripts, such as Cherokee, Coptic and Syriac, got slightly *worse*. **H3 holds:** for the 30 languages paying at least 2×, adding 1,000 merges cuts held-out tokens by a median **46.7%** [95% CI 41.0, 52.3], against 3.5% for English. Across languages, the saving tracks the tax (Spearman 0.90). With 3,000 merges, 70 of 102 languages reach parity with English (≤ 1.1×).
  An exploratory out-of-domain check, which applies the Bible-trained merges to the Universal Declaration of Human Rights, keeps most of the gain for high-tax languages (median 31% vs 41% in domain). But it shows that the merges are partly domain vocabulary: English gains nothing, and four Mayan languages gain 4–15%. Parity is a measurement of the token side of vocabulary extension. Using it in a model still requires training embeddings for the new tokens.
---

# 1. Problem statement

Language models bill, budget and truncate by the **token**. Subword tokenizers are trained mostly on English and a few other high-resource languages, so other languages are split into many more pieces for the same content: up to about 15× in Petrov et al. [1], and about 5× in commercial APIs [2]. The consequences are direct:

* **Cost.** Per-token pricing becomes a per-language surcharge [2].
* **Latency.** More tokens mean more decoding steps.
* **Capacity.** Fewer words fit into the context window.
* **Quality.** Over-segmentation correlates with worse downstream performance [3].

Larger vocabularies help, and so does adding language-specific tokens and continuing training [4]. Both raise practical questions. How much of the tax has the move to a 200k vocabulary removed? And how many extra vocabulary entries does a given language actually need?

# 2. Hypotheses (pre-registered)

We wrote `paper/PREREGISTRATION.md` before tokenizing any of the corpus. At that point we had seen only its README, licence and list of file names.

* **H1 (measurement).** On `o200k_base`, the median language's premium is ≥ 1.5, and the maximum is ≥ 4.
* **H2.** Going from `cl100k_base` to `o200k_base` lowers the premium in ≥ 75% of languages. But ≥ 25% of languages still have an `o200k_base` premium of ≥ 2.
* **H3 (main).** Among languages with an `o200k_base` premium ≥ 2, adding K = 1,000 Parity merges cuts held-out tokens by a median of ≥ 20%. For English, the same K cuts tokens by < 10%.

# 3. Related work

Petrov et al. [1] and Ahia et al. [2] established the tax and its economic cost. Rust et al. [3] tied over-segmentation (fertility) to downstream quality. Chinese LLaMA [4] is the standard practical fix: add 20k Chinese tokens to LLaMA's vocabulary and continue pre-training. MYTE [5] redesigns byte encoding around morphemes and makes encodings shorter for all 99 languages it tests. Parity sits between these. It is a bolt-on to an existing tokenizer, like [4], and we measure it systematically across 102 languages on held-out text, with the budget K as a variable.

# 4. Method

## 4.1 Data

The multilingual Bible corpus [6] (`christos-c/bible-corpus`, commit `44e5fca`, CC0) has verses aligned by id across translations. We drop the four pre-tokenized duplicates and keep the **102 languages** that share at least 500 test verses with English. 44 of them have only the New Testament.

* **Test set:** the books of Mark and Romans; only verses that also exist in English, 677–1,111 per language.
* **Train set:** every other verse in the language.

## 4.2 Tokenizers

* `cl100k_base` (GPT-4) and `o200k_base` (GPT-4o), via tiktoken.
* DeepSeek-V3's `tokenizer.json`.
* Anthropic's legacy Claude `tokenizer.json`.

The last two files are taken from the litellm package (v1.113.4), which redistributes them. The premium of language L is the number of tokens for L's test verses divided by the number for the same verses in English.

## 4.3 Parity

Parity continues BPE training on top of a frozen base. We run `o200k_base` on the language's train text. Inside each pre-token (the base's own regex split), we count adjacent token pairs and append the most frequent pair as a new merge, K times. Pair counts are updated incrementally, and ties go to the pair seen first. To encode, we apply the base tokenizer and then the new merges in the order they were learned. New ids start after the base vocabulary, so base behaviour is unchanged, and the first k merges of a run form a valid smaller extension. Everything runs on a CPU: the analysis takes 4.7 minutes for all 102 languages.

## 4.4 Statistics

* Premium CIs: 1,000 bootstrap resamples of test verses.
* The H3 median CI: bootstrap over languages.

# 5. Results

![The language tax per language: o200k_base vs cl100k_base (log scale).](figures/fig1_premium.png)

## 5.1 H1: a large but narrower tax (narrowly not supported)

| Tokenizer | Vocabulary | Median premium | 90th percentile | Max |
|---|---|---|---|---|
| Claude (legacy) | 65k | 2.02 | 5.89 | 13.06 |
| cl100k_base | 100k | 1.91 | 5.47 | 9.19 |
| DeepSeek-V3 | 129k | 1.79 | 3.64 | 9.28 |
| **o200k_base** | 200k | **1.50** | 3.31 | 9.79 |

On `o200k_base`, the median language pays **1.497×**, just below the pre-registered 1.5, so H1 is not supported as stated. The maximum, **9.79×** for Ojibwa, clears the second condition easily. The tax is heavy-tailed:

* **Worst:** syllabaries and historical scripts (Ojibwa 9.8×, Coptic 8.4×, Cherokee 7.2×, Syriac 4.4×), indigenous languages of the Americas (Chinantec 6.8×, Camsa 4.3×, Amuzgo 4.2×), and Amharic (4.1×).
* **Cheapest:** some languages are *cheaper* than English because their text is shorter (Arabic 0.91×, Latin 0.93×, Hebrew 0.98×).

## 5.2 H2: bigger vocabularies help most languages, not the worst ones (supported)

From `cl100k_base` to `o200k_base`, the premium falls in **95.1%** of languages; Hebrew goes from 2.31× to 0.98× and Arabic from 1.81× to 0.91×. Still, **29.4%** of languages pay at least 2×. Apart from English itself, the only languages that did *not* improve are among the most expensive: Ojibwa (9.19 → 9.79), Coptic, Cherokee and Syriac. The larger vocabulary was spent on languages that already had decent coverage.

## 5.3 H3: a thousand merges halve the high tax (supported)

![Held-out token savings vs the number of added merges. Bands are interquartile ranges.](figures/fig2_reduction.png)

For the 30 languages with premium ≥ 2, 1,000 Parity merges cut held-out test tokens by a median **46.7%** [41.0, 52.3]. For English, the same budget saves **3.5%**. Savings grow with the tax: the Spearman correlation between a language's premium and its saving at K = 1,000 is **0.90**.

| Merges added (K) | 100 | 300 | 1,000 | 3,000 | 10,000 |
|---|---|---|---|---|---|
| Premium ≥ 2 (30 languages), median saving | 29.1% | 37.7% | 46.7% | 51.8% | 55.0% |
| Premium < 1.5 (51 languages), median saving | 6.1% | 10.5% | 17.0% | 23.4% | 29.6% |
| English | 1.1% | 2.0% | 3.5% | 4.7% | 5.4% |

![Premium vs English before and after 1,000 Parity merges.](figures/fig3_before_after.png)

**How many merges to reach parity?** We count a language as reaching parity at premium ≤ 1.1 against *unextended* English. That happens with no merges for 10 languages, at K ≤ 300 for 8, at K = 1,000 for 24, at K = 3,000 for 28 and at K = 10,000 for 10. 22 languages do not reach it within 10,000 merges. Several of these, Ojibwa and Chinantec among them, have long, morphologically rich words, and even after 10,000 merges they still pay 1.5–2×. The median premium across all 102 languages falls from 1.50 to **1.14** at K = 1,000 and to **0.94** at K = 10,000.

## 5.4 Out of domain: the Universal Declaration of Human Rights (exploratory)

Bible text is a narrow domain, and train and test come from the same book collection. So, after the main analysis, we applied each language's 1,000 merges to its translation of the UDHR (nltk_data `udhr2`, matched by ISO 639-3 code; 58 languages; files under 2,000 characters skipped as stubs).

* **High-tax languages keep most of the gain.** For the 10 high-tax languages in the match, the median saving is **30.7%** out of domain, against 41.0% in domain. Amharic goes from 71% to 49%, Burmese from 50% to 35%, and Achuar and Ashaninka hold at 38–39%.
* **The merges are partly domain vocabulary.** English's merges are archaic Bible words (" saith", " tabernacle", " begat") and save exactly **0%** on the UDHR.
* **Some languages barely transfer.** Four Mayan languages (Cakchiquel, Mam, Q'eqchi', K'iche') keep only 4–15%. A likely cause is that their Bible and UDHR translations use different spelling conventions.
* **The tax itself is consistent across domains.** Premiums rank similarly on the two corpora (Spearman 0.80).

# 6. Discussion

**The tax is narrowing, but not for those who pay most.** The 200k vocabulary pulled the median from 1.9× to 1.5×. But it did nothing for syllabaries such as Cherokee and Ojibwa, which got slightly worse, and 29% of languages still pay double.

**Vocabulary is cheap where it matters.** A thousand merges is 0.5% of `o200k_base`'s vocabulary, yet it halves the tokens for high-tax languages and does almost nothing for English. A vocabulary budget spent per language, in proportion to its tax, buys far more than a global increase. This is the quantitative case for vocabulary extension such as [4], and Parity can size it per language before any training is spent.

**What this does not show.** New tokens need embeddings and output weights, so a model must be trained (or adapted) to use them, as in [4]. Parity measures what that training could recover on the token side. It says nothing about model quality. Merges should also be learned from text in the target domain: the out-of-domain check shows that part of the gain is domain vocabulary.

**A pricing remedy needs no training.** Providers could bill per character-equivalent (tokens ÷ the language's premium) using a table like ours. The premiums are stable across domains (Spearman 0.80), which makes such a table workable.

# 7. Limitations

* **One parallel corpus.** Religious translations differ in register and orthography from everyday text. The UDHR check is small (58 languages) and exploratory.
* **Approximate parallelism.** Verse alignment is approximate (some translations merge verses), and translation style affects length.
* **Tokenizer coverage.** The legacy Claude tokenizer is older than current Claude models, and we could not obtain other popular tokenizers offline (Llama 3, Gemma, Qwen).
* **No model in the loop.** We count tokens only; model quality is not measured.
* **Train size varies.** New Testament–only languages have about 6,800 train verses against about 30,000 for full Bibles. This may understate Parity for low-resource languages.

# 8. Conclusion

The tokenizer language tax is smaller in GPT-4o's tokenizer than in GPT-4's (median 1.50× vs 1.91×), but it stays heavy-tailed: 29% of 102 languages pay at least double, and the worst pay nearly 10×. Adding just 1,000 merges learned for one language, on top of a frozen tokenizer, halves the held-out tokens for high-tax languages (−47%) and barely moves English (−3.5%). Vocabulary is worth most where the tax is highest. Code, per-language tables, tests and a Colab notebook are released.

# References

1. A. Petrov, E. La Malfa, P. H. S. Torr, A. Bibi. *Language Model Tokenizers Introduce Unfairness Between Languages.* NeurIPS 2023. arXiv:2305.15425.
2. O. Ahia, S. Kumar, H. Gonen, J. Kasai, D. R. Mortensen, N. A. Smith, Y. Tsvetkov. *Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models.* EMNLP 2023.
3. P. Rust, J. Pfeiffer, I. Vulić, S. Ruder, I. Gurevych. *How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models.* ACL 2021.
4. Y. Cui, Z. Yang, X. Yao. *Efficient and Effective Text Encoding for Chinese LLaMA and Alpaca.* arXiv:2304.08177, 2023.
5. T. Limisiewicz, T. Blevins, H. Gonen, O. Ahia, L. Zettlemoyer. *MYTE: Morphology-Driven Byte Encoding for Better and Fairer Multilingual Language Modeling.* ACL 2024.
6. C. Christodoulopoulos, M. Steedman. *A Massively Parallel Corpus: the Bible in 100 Languages.* Language Resources and Evaluation 49(2), 2015.
