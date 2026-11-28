"""Core text-statistics functions (no file or command-line code here)."""

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Tuple

from .errors import EmptyInputError, InvalidInputError

# A word = letters/digits (any language), optionally joined by inner
# apostrophes or hyphens: "don't", "well-known". Punctuation is ignored.
WORD_PATTERN = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "he", "i", "in", "is", "it", "its", "of", "on", "or",
    "she", "that", "the", "their", "they", "this", "to", "was", "we",
    "were", "will", "with", "you",
})


def tokenize(text: str) -> List[str]:
    """Split text into lower-case words."""
    if not isinstance(text, str):
        raise InvalidInputError("text must be a string")
    return [match.lower() for match in WORD_PATTERN.findall(text)]


def word_count(words: Iterable[str]) -> int:
    """Return how many words there are."""
    return len(list(words))


def top_words(words: Iterable[str], n: int = 5) -> List[Tuple[str, int]]:
    """Return the n most common words as (word, count).

    Ties are broken alphabetically so the result is always the same.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise InvalidInputError("n must be a whole number of 1 or more")
    counts = Counter(words)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:n]


def average_word_length(words: List[str]) -> float:
    """Average number of characters per word, rounded to 2 decimals."""
    if not words:
        raise EmptyInputError("there are no words to average")
    return round(sum(len(word) for word in words) / len(words), 2)


def analyze_text(text: str, top_n: int = 5,
                 exclude_stopwords: bool = False) -> Dict[str, Any]:
    """Return all statistics for a piece of text as a dictionary."""
    words = tokenize(text)
    if not words:
        raise EmptyInputError("the text contains no words")
    ranked_pool = words
    if exclude_stopwords:
        ranked_pool = [w for w in words if w not in STOPWORDS]
    return {
        "total_words": word_count(words),
        "unique_words": len(set(words)),
        "average_word_length": average_word_length(words),
        "longest_word": max(words, key=len),
        "top_words": top_words(ranked_pool, top_n),
    }
