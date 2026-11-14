"""Text cleaning and tokenization shared by all stages.

No runtime downloads: stop words come from scikit-learn and the Porter stemmer
shipped with nltk is a pure-Python algorithm that needs no nltk data.
"""
from __future__ import annotations

import html
import re
import sys
from typing import Dict, List, Sequence

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# [[VIDEOID:abc123]] or [[ASIN:B000000000 Some product name]]
_MEDIA_RE = re.compile(r"\[\[([A-Za-z_]+):([^\]]*)\]\]")
_TAG_RE = re.compile(r"</?[a-zA-Z][^>]{0,200}>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Stop words plus single letters (left over from contractions such as "don't").
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) | frozenset("abcdefghijklmnopqrstuvwxyz")


def _media_repl(match: "re.Match[str]") -> str:
    """Drop media markers; keep free text that follows an embedded id."""
    kind = match.group(1).upper()
    if kind == "VIDEOID":
        return " "
    parts = match.group(2).strip().split(None, 1)
    if len(parts) == 2:
        return " " + parts[1] + " "
    return " "


def clean_text(text) -> str:
    """Remove HTML tags, media markers and URLs, then collapse whitespace."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = html.unescape(text)
    text = _MEDIA_RE.sub(_media_repl, text)
    text = _TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = text.replace(" ", " ")
    return _WS_RE.sub(" ", text).strip()


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokens of an already cleaned string.

    Tokens are interned so that large token lists only store pointers.
    """
    return [sys.intern(t) for t in _TOKEN_RE.findall(text.lower())]


class TokenTransform:
    """Optional stop-word removal, Porter stemming and bigram expansion.

    Applied on top of ``tokenize`` output, so one base tokenization can be
    reused for several analyzer variants.
    """

    def __init__(self, remove_stop: bool = True, stem: bool = False, bigram: bool = False):
        self.remove_stop = bool(remove_stop)
        self.stem = bool(stem)
        self.bigram = bool(bigram)
        self._stem_cache: Dict[str, str] = {}
        self._stemmer = None
        if self.stem:
            from nltk.stem.porter import PorterStemmer  # no nltk data needed

            self._stemmer = PorterStemmer()

    @property
    def name(self) -> str:
        return "stop={}|stem={}|bigram={}".format(
            int(self.remove_stop), int(self.stem), int(self.bigram)
        )

    def _stem_token(self, token: str) -> str:
        cached = self._stem_cache.get(token)
        if cached is None:
            cached = sys.intern(self._stemmer.stem(token))
            self._stem_cache[token] = cached
        return cached

    def __call__(self, tokens: Sequence[str]) -> List[str]:
        out = list(tokens)
        if self.remove_stop:
            out = [t for t in out if t not in STOP_WORDS]
        if self.stem:
            out = [self._stem_token(t) for t in out]
        if self.bigram and len(out) > 1:
            out = out + [a + "_" + b for a, b in zip(out, out[1:])]
        return out
