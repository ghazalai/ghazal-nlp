"""A lossless Persian subword tokenizer: Unigram, 32,000 entries. It needs the Hugging Face tokenizers library
(``pip install ghazal-nlp[tokenizer]``).

IDs 0-63 are controls (``<unk>``, ``<s>``, ``</s>``, ``<pad>``, then chat, media and reserved slots), 64-319 are the 256
bytes, so any text encodes and decodes back exactly. Every digit is its own token."""

from __future__ import annotations

from itertools import groupby
from pathlib import Path

DATA = Path(__file__).parent / "data" / "tokenizer.json"
BYTES = 64


class Tokenizer:
    def __init__(self, path: str | Path = DATA):
        try:
            import tokenizers
        except ImportError as e:
            raise ImportError("the tokenizer needs: pip install 'ghazal-nlp[tokenizer]'") from e
        self.hf = tokenizers.Tokenizer.from_file(str(path))

    def encode(self, text: str) -> list[int]:
        return self.hf.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.hf.decode(_mend(list(run))) for text, run in groupby(ids, lambda i: i >= BYTES) if text)

    def count(self, text: str) -> int:
        return len(self.encode(text))


def _mend(ids: list[int]) -> list[int]:
    # A byte run that is not valid UTF-8 decodes to U+FFFD, so later IDs can't change text already decoded.
    out, run = [], bytearray()
    for i in [*ids, -1]:
        if BYTES <= i < BYTES + 256:
            run.append(i - BYTES)
            continue
        out += [BYTES + b for b in run.decode("utf-8", "replace").encode()]
        run.clear()
        out += [i] if i >= 0 else []
    return out
