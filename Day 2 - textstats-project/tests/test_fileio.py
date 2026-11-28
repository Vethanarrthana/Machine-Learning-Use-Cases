"""Tests for reading files: normal, missing, empty, invalid."""

import pytest

from textstats.errors import (EmptyInputError, InvalidInputError,
                              MissingFileError)
from textstats.fileio import read_text_file


def test_reads_a_normal_file(tmp_path):
    path = tmp_path / "ok.txt"
    path.write_text("hello world", encoding="utf-8")
    assert read_text_file(path) == "hello world"


def test_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(MissingFileError, match="File not found"):
        read_text_file(tmp_path / "nope.txt")


def test_empty_file_raises_clear_error(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("")
    with pytest.raises(EmptyInputError, match="empty"):
        read_text_file(path)


def test_whitespace_only_file_counts_as_empty(tmp_path):
    path = tmp_path / "blank.txt"
    path.write_text("  \n\t\n ")
    with pytest.raises(EmptyInputError):
        read_text_file(path)


def test_directory_is_rejected(tmp_path):
    with pytest.raises(InvalidInputError, match="Not a regular file"):
        read_text_file(tmp_path)


def test_non_utf8_file_is_rejected(tmp_path):
    path = tmp_path / "binary.dat"
    path.write_bytes(b"\xff\xfe\x00\x80abc")
    with pytest.raises(InvalidInputError, match="UTF-8"):
        read_text_file(path)


def test_utf8_bom_is_removed(tmp_path):
    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbfhello")
    assert read_text_file(path) == "hello"
