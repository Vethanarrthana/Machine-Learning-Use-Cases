"""Tests for the core statistics functions (normal, empty, invalid input)."""

import pytest

from textstats.analyzer import (STOPWORDS, analyze_text,
                                average_word_length, tokenize, top_words)
from textstats.errors import EmptyInputError, InvalidInputError


def test_tokenize_normal_text_lowercases_and_drops_punctuation():
    assert tokenize("Hello, World!") == ["hello", "world"]


def test_tokenize_keeps_apostrophes_and_hyphens_inside_words():
    assert tokenize("It's a well-known fact") == [
        "it's", "a", "well-known", "fact"]


def test_tokenize_separates_words_joined_by_punctuation():
    # A naive text.split() would give the single token "hello,world".
    assert tokenize("hello,world") == ["hello", "world"]


def test_tokenize_ignores_stand_alone_dashes_and_symbols():
    assert tokenize("wait — what ... ???") == ["wait", "what"]


def test_tokenize_empty_and_blank_text_gives_no_words():
    assert tokenize("") == []
    assert tokenize("   \n\t ") == []


def test_tokenize_rejects_non_string_input():
    with pytest.raises(InvalidInputError):
        tokenize(123)


def test_top_words_orders_by_count_then_alphabetically():
    words = ["b", "a", "b", "c", "a", "d"]
    assert top_words(words, 3) == [("a", 2), ("b", 2), ("c", 1)]


def test_top_words_rejects_invalid_n():
    for bad in (0, -1, 2.5, "3", True):
        with pytest.raises(InvalidInputError):
            top_words(["a"], bad)


def test_average_word_length_normal_and_empty():
    assert average_word_length(["a", "abc"]) == 2.0
    with pytest.raises(EmptyInputError):
        average_word_length([])


def test_analyze_text_full_result():
    stats = analyze_text("the cat and the hat", top_n=2)
    assert stats["total_words"] == 5
    assert stats["unique_words"] == 4
    assert stats["average_word_length"] == 3.0
    assert stats["longest_word"] == "the"
    assert stats["top_words"] == [("the", 2), ("and", 1)]


def test_analyze_text_with_only_punctuation_raises_empty_error():
    with pytest.raises(EmptyInputError):
        analyze_text("!!! ... ---")


def test_exclude_stopwords_removes_common_words_from_top_list():
    stats = analyze_text("the cat the cat the dog", 5, exclude_stopwords=True)
    listed = [word for word, _ in stats["top_words"]]
    assert "the" not in listed and "the" in STOPWORDS
    assert stats["total_words"] == 6   # total still counts every word


def test_unicode_words_are_handled():
    assert tokenize("Café ÉCOLE naïve") == ["café", "école", "naïve"]
