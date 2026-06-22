# Pre-registration: Parity

Written before any tokenization of the corpus. What the author had seen: the corpus README, its licence and its list of file names. Anything not listed here is reported as exploratory.

## Data
The multilingual Bible corpus of Christodoulopoulos & Steedman (`christos-c/bible-corpus`, commit `44e5fca`, CC0). Verses are aligned across languages by their `id`.

* **Languages.** Every file, except the four pre-tokenised duplicates (spaces inserted by a tokenizer). A language is kept if it shares at least 500 test verses with English.
* **Split.** Test = the books of Mark and Romans (`b.MAR`, `b.ROM`). Train = every other verse in that language. Only test verses that also exist in English are scored.
* **Premium.** For a tokenizer T and language L: tokens(T, L's test verses) / tokens(T, the same verses in English).

## Tokenizers
OpenAI `cl100k_base` and `o200k_base` (tiktoken), DeepSeek-V3 (`tokenizer.json`) and Anthropic's legacy Claude tokenizer (`tokenizer.json`). The last two are taken from files that the litellm package distributes, and their provenance is recorded. Each one is applied to the raw verse text, with no special tokens.

## Parity (the method under test)
Extend a frozen BPE tokenizer for one language without retraining anything that exists. Run the base tokenizer on the language's *train* text. Then repeat K times: count adjacent token pairs inside each pre-token (the base tokenizer's own regex split) and append the most frequent pair as a new merge. To encode, apply the base tokenizer, then the new merges in the order they were learned. Ties are broken by the pair's first appearance. The base for H3 is `o200k_base`.

## Hypotheses
* **H1 (measurement).** On `o200k_base`, the median language's premium is at least 1.5, and the largest premium is at least 4.
* **H2.** Going from `cl100k_base` to `o200k_base` lowers the premium in at least 75% of languages. But in at least 25% of languages the `o200k_base` premium is still at least 2.
* **H3 (main).** Among languages with an `o200k_base` premium of 2 or more, adding K = 1,000 Parity merges cuts held-out test tokens by a median of at least 20%. Adding K = 1,000 merges for **English** cuts English test tokens by less than 10%. In other words, the extra tokens are worth more where the tax is higher.

## Also reported (planned, descriptive)
Premiums for every language and tokenizer. The held-out token reduction for K ∈ {100, 300, 1,000, 3,000, 10,000}. The smallest K at which a language's premium falls to 1.1 or below, measured against unextended English. Bootstrap CIs over verses.

## Not planned in advance
Any other split, tokenizer, base, K or grouping (e.g. by script) is exploratory and will be labelled as such.
