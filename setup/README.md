# Parity setup: plan for the tokenizer language tax

| Tool | What it does |
|---|---|
| `parity-plan cost --mix ... --tokens N` | Expected tokens per request on each tokenizer for your language mix, per language, versus all-English. |
| `parity-plan budget <lang> <N>` | Rescales a limit sized for English (max_tokens, chunk size, history window) for one language. |
| `parity-plan measure pairs.jsonl` | Premiums on your own parallel text (`{"lang", "text", "en"}` per line). Pass the output with `--premiums` to the other commands. |
| `parity-plan languages` | The 102 measured languages, from highest tax to lowest. |
| `parity.fit(texts, k=1000)` | Self-hosted models only: learn per-language merges (the paper's H3; new tokens still need embedding training). |
| `skills/language-tax` | Claude Code skill: size limits per language when building multilingual LLM features. |

```bash
pip install "parity-tokenizer-language-tax @ git+https://github.com/TheVaibhavKapoor/parity-tokenizer-language-tax"
mkdir -p .claude/skills && cp -r setup/claude-code/skills/language-tax .claude/skills/
```

## What is measured and what is not

| Part | Evidence |
|---|---|
| Per-language premiums on four tokenizers | Pre-registered H1/H2: held-out Bible books, 102 languages, with CIs in `results/results.json`. |
| The premiums carry to other domains | Exploratory: on the UDHR the ranking held, but levels were a median 27% higher. Use `measure` for your domain. |
| 1,000 merges cut the high tax by about half | Pre-registered H3 (46.7% median for languages paying ≥ 2×); 31% out of domain. |
| Cost and budget arithmetic | Arithmetic on the measured premiums. Not a separate experiment. |
| `claude-legacy` stands for Claude | No. It is an older public tokenizer; current Claude tokenizers are not public. |
| Two-letter language codes | Mapped by hand to the corpus names. `parity-plan languages` shows the names. |
