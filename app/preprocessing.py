from __future__ import annotations

import re
import string
from dataclasses import dataclass
from typing import Dict, List
from urllib.parse import urlsplit

CHARS = list(string.ascii_lowercase + string.digits + "./:-_?=&%#@+")
DEFAULT_PAD_IDX = 0
DEFAULT_UNK_IDX = 1
DEFAULT_MAX_LEN = 120


@dataclass(frozen=True)
class ParsedURL:
    raw: str
    normalized: str
    host: str
    path: str
    query: str
    fragment: str


def normalize_url(url: str, max_len: int = DEFAULT_MAX_LEN) -> str:
    value = str(url).strip().lower()
    value = re.sub(r"^https?://", "", value)
    value = re.sub(r"^ftp://", "", value)
    value = re.sub(r"^www\.", "", value)
    value = value.replace(" ", "")
    return value[:max_len]


def parse_url(url: str) -> ParsedURL:
    normalized = normalize_url(url, max_len=2048)
    candidate = normalized if "://" in normalized else f"http://{normalized}"

    try:
        split = urlsplit(candidate)
        host = (split.hostname or "").lower()
        if host.startswith("www."):
            host = host[4:]
        path = split.path or ""
        query = split.query or ""
        fragment = split.fragment or ""
    except Exception:
        host = ""
        path = ""
        query = ""
        fragment = ""

    return ParsedURL(
        raw=str(url),
        normalized=normalized,
        host=host,
        path=path,
        query=query,
        fragment=fragment,
    )


def normalize_host(url: str, max_len: int = DEFAULT_MAX_LEN) -> str:
    parsed = parse_url(url)
    host = parsed.host or normalize_url(url, max_len=max_len)
    return host[:max_len]


def build_default_vocab() -> Dict[str, int]:
    return {char: idx + 2 for idx, char in enumerate(CHARS)}


def encode_url(
    url: str,
    stoi: Dict[str, int],
    max_len: int = DEFAULT_MAX_LEN,
    pad_idx: int = DEFAULT_PAD_IDX,
    unk_idx: int = DEFAULT_UNK_IDX,
) -> List[int]:
    normalized = normalize_url(url, max_len=max_len)
    tokens = [pad_idx] * max_len
    for i, char in enumerate(normalized):
        tokens[i] = stoi.get(char, unk_idx)
    return tokens