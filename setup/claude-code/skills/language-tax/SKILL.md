---
name: language-tax
description: Use when building or reviewing an LLM feature that serves non-English users, such as setting max_tokens, context or history limits, RAG chunk sizes, per-user token quotas or pricing, or choosing a model for a multilingual product.
---

# Size LLM limits per language

The same content costs more tokens in most languages than in English. On GPT-4o's
tokenizer the median of 102 languages pays 1.5×, 29% pay at least 2×, and the worst pays 9.8×.
Limits tuned on English text therefore truncate, overcharge or under-retrieve for everyone else.

1. **Find the languages** the feature serves, and their traffic share if known.
2. **Get the premiums:** `parity-plan cost --mix <lang=share,...> --tokens <typical English size>`.
   For a known domain with parallel text, run `parity-plan measure` first and pass `--premiums`.
3. **Scale limits per language,** not globally: `max_tokens`, history windows, chunk sizes and
   quotas. `parity-plan budget <lang> <english limit>` gives the factor. Count chunk sizes in
   tokens of the target language, or the high-tax languages get chunks with less content.
4. **Choose the model with the tax in mind.** Compare tokens per request across tokenizers
   for the real mix, then multiply by each model's price.
5. **Say what is estimated.** The premiums were measured on Bible text and their levels shift by
   domain (27% higher on the UDHR). Current Claude and Gemini tokenizers are not public. Measure
   with the provider's token-counting endpoint on your own parallel text.
