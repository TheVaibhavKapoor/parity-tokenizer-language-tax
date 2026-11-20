# Literature: the tokenizer "language tax"

Five papers that frame the problem, plus the data source. Facts were checked against the abstract or official page. Anything not checked is marked *(unverified)*.

## 1. Language Model Tokenizers Introduce Unfairness Between Languages
Petrov, La Malfa, Torr, Bibi. NeurIPS 2023. arXiv:2305.15425.

Measures how many tokens popular tokenizers need for the same parallel text in different languages. Some languages need **up to ~15× more tokens** than English, and byte-level and character-level models still show gaps above 4× for some language pairs. Speakers of those languages pay more, wait longer and fit less into the context window.
**Relevance:** defines the premium we measure (tokens relative to English on parallel text) and the problem we try to reduce.

## 2. Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models
Ahia, Kumar, Gonen, Kasai, Mortensen, Smith, Tsvetkov. EMNLP 2023, pp. 9904–9923.

Studies OpenAI's API on multilingual benchmarks in 22 typologically diverse languages. Tokenizers over-fragment some languages and scripts, and some languages need about **5× as many tokens** for the same content, so their speakers pay more per request and often get worse results.
**Relevance:** the economic framing. Per-token pricing turns the premium into a direct surcharge.

## 3. How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models
Rust, Pfeiffer, Vulić, Ruder, Gurevych. ACL 2021.

Introduces *fertility* (subwords per word) as a tokenizer-quality measure. Replacing a multilingual tokenizer with a dedicated monolingual one improves downstream performance for many languages, even with the same model.
**Relevance:** over-segmentation costs accuracy as well as money, which motivates per-language vocabulary.

## 4. Efficient and Effective Text Encoding for Chinese LLaMA and Alpaca
Cui, Yang, Yao. 2023. arXiv:2304.08177.

LLaMA's vocabulary covered fewer than a thousand Chinese characters, so each character took 3–4 byte tokens. The authors train a 20,000-token Chinese SentencePiece vocabulary and merge it into LLaMA's 32,000 (about 18,000 new entries, giving 49,953 tokens), resize the embeddings and continue pre-training.
**Relevance:** the standard practical fix is per-language vocabulary extension followed by continued training. Parity measures the token side of that fix systematically, across ~100 languages and with held-out text, before any training is spent.

## 5. MYTE: Morphology-Driven Byte Encoding for Better and Fairer Multilingual Language Modeling
Limisiewicz, Blevins, Gonen, Ahia, Zettlemoyer. ACL 2024, pp. 15059–15076. arXiv:2403.10691.

Replaces character-based byte codes with morpheme-based ones. The encodings are shorter for all 99 languages analysed, with the largest gains for non-European languages and non-Latin scripts.
**Relevance:** a redesign of the encoding from scratch, while Parity is a bolt-on to an existing tokenizer. Both aim at equal-length encodings across languages.

## Data: A Massively Parallel Corpus: the Bible in 100 Languages
Christodoulopoulos and Steedman. *Language Resources and Evaluation* 49(2), 2015. Released as `christos-c/bible-corpus` (CC0).

Verse-aligned translations in about 100 languages. We use its alignment for parallel token counts and its book structure for a clean train/test split.

## Further related work
- **Parity-aware BPE** (Foroutan et al., ACL 2026, arXiv:2508.04796). Modifies BPE training so that each merge helps the currently worst-compressed language, giving one shared vocabulary with more equal token counts. Same goal as ours; we instead add merges per language on top of a frozen production tokenizer, and compare a shared budget in `scripts/exploratory_validation.py`.
- **Yamaguchi, Villavicencio, Aletras** (arXiv:2406.11477; Computational Linguistics). Vocabulary expansion for low-resource languages with about 30K target sentences; a small number of new tokens is often enough.
- Byte-premium measurements across languages and embedding-initialisation methods for new tokens (e.g. WECHSEL, FOCUS) are relevant to using Parity merges in a model; we do not evaluate a model.

## What is missing, and what we test
Prior work measures the tax, or fixes it with heavy redesign or retraining. We pre-register and measure two things: how much a **cheap, frozen-base extension** of a modern tokenizer (`o200k_base`) recovers on held-out text, and whether those extra vocabulary entries are worth more for high-tax languages than for English.
