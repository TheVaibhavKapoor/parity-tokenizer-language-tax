# Agent guide: Parity (tokenizer language tax)

This repo measures how many more tokens 102 languages need than English, on four tokenizers.
Use it when the user builds or prices an LLM feature for non-English users. Read `setup/README.md` first.

## What to do
* `pip install -e .`, then run `parity-plan cost --mix <their languages> --tokens <typical size>`.
* When you set max_tokens, history windows, RAG chunk sizes or quotas, scale them per language
  (`parity-plan budget`). Follow `setup/claude-code/skills/language-tax/SKILL.md`.
* If the user has parallel text from their domain, run `parity-plan measure` and use `--premiums`.
* Vocabulary extension (`parity.fit`) only helps self-hosted models that will be fine-tuned.

## Rules
* The premiums come from Bible text. Say that, and that levels shift by domain.
* `claude-legacy` is not the current Claude tokenizer. Don't present it as one.
* Tests: `python -m pytest -q`.
