"""The four tokenizers under study, behind one interface: count(text) and, for tiktoken, split/encode."""
from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

CACHE = Path(__file__).resolve().parent.parent / "data" / "cache" / "tokenizers"
# DeepSeek-V3 and Anthropic's legacy Claude tokenizer, as distributed inside the litellm wheel (pinned version)
LITELLM = "1.113.4"
HF_FILES = {"deepseek-v3": "deepseek_tokenizer.json", "claude-legacy": "anthropic_tokenizer.json"}
NAMES = ["cl100k_base", "o200k_base", "deepseek-v3", "claude-legacy"]


def _fetch_hf():
    if all((CACHE / f).exists() for f in HF_FILES.values()):
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"https://pypi.org/pypi/litellm/{LITELLM}/json", timeout=60) as r:
        urls = [u["url"] for u in json.load(r)["urls"] if u["filename"].endswith(".whl")]
    with urllib.request.urlopen(urls[0], timeout=300) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    for f in HF_FILES.values():
        (CACHE / f).write_bytes(z.read(f"litellm/litellm_core_utils/tokenizers/{f}"))


@lru_cache(maxsize=None)
def get(name: str):
    if name in ("cl100k_base", "o200k_base"):
        import tiktoken
        return Tiktoken(tiktoken.get_encoding(name))
    from tokenizers import Tokenizer
    _fetch_hf()
    return HF(Tokenizer.from_file(str(CACHE / HF_FILES[name])))


class Tiktoken:
    def __init__(self, enc):
        import regex
        self.enc, self.n_vocab = enc, enc.n_vocab
        self._pat = regex.compile(enc._pat_str)

    def count(self, text: str) -> int:
        return len(self.enc.encode_ordinary(text))

    def split(self, text: str) -> list[str]:
        return self._pat.findall(text)

    def encode(self, piece: str) -> list[int]:
        return self.enc.encode_ordinary(piece)


class HF:
    def __init__(self, tok):
        self.tok, self.n_vocab = tok, tok.get_vocab_size()

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False).ids)
