"""Parity: measure the tokenizer 'language tax' and cut it with per-language merges."""
from .extend import Extension, learn_merges

__all__ = ["Extension", "learn_merges", "fit", "premium"]
__version__ = "0.1.0"


def fit(texts, k: int = 1000, base: str = "o200k_base") -> Extension:
    """Learn k extra merges for one language on top of a frozen tiktoken base."""
    from .tokenizers import get
    tok = get(base)
    return Extension(tok.split, tok.encode, tok.n_vocab).fit(list(texts), k)


def premium(texts, english, tokenizer: str = "o200k_base") -> float:
    """Tokens for `texts` divided by tokens for their English translations `english`."""
    from .tokenizers import get
    tok = get(tokenizer)
    return sum(tok.count(t) for t in texts) / sum(tok.count(t) for t in english)
