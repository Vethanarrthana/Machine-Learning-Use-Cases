"""Tests for the command line: output, exit codes and error messages."""

import json
import subprocess
import sys
from pathlib import Path

from textstats.cli import main

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def write_file(tmp_path, text):
    path = tmp_path / "input.txt"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_cli_prints_report_for_normal_file(tmp_path, capsys):
    path = write_file(tmp_path, "the cat and the hat")
    assert main([path, "-n", "1"]) == 0
    output = capsys.readouterr().out
    assert "Total words     : 5" in output
    assert "Average length  : 3.0" in output
    assert "1. the" in output


def test_cli_missing_file_prints_error_and_returns_1(tmp_path, capsys):
    assert main([str(tmp_path / "missing.txt")]) == 1
    captured = capsys.readouterr()
    assert "Error: File not found" in captured.err
    assert captured.out == ""


def test_cli_empty_file_prints_error_and_returns_1(tmp_path, capsys):
    assert main([write_file(tmp_path, "")]) == 1
    assert "Error: File is empty" in capsys.readouterr().err


def test_cli_invalid_top_value_is_rejected(tmp_path, capsys):
    path = write_file(tmp_path, "some words here")
    for bad in ("0", "-3", "abc"):
        try:
            main([path, "--top", bad])
            raise AssertionError("argparse should have exited")
        except SystemExit as exit_info:
            assert exit_info.code == 2
    assert "--top" in capsys.readouterr().err


def test_cli_json_output_is_valid_json(tmp_path, capsys):
    path = write_file(tmp_path, "a b a")
    assert main([path, "--json", "-n", "1"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["total_words"] == 3
    assert data["top_words"] == [{"word": "a", "count": 2}]


def test_cli_reads_from_stdin(monkeypatch, capsys):
    import io
    monkeypatch.setattr(sys, "stdin", io.StringIO("to be or not to be"))
    assert main(["-", "-n", "1"]) == 0
    assert "<stdin>" in capsys.readouterr().out


def test_main_script_runs_end_to_end():
    """Run `python main.py sample.txt` exactly as a user would."""
    result = subprocess.run(
        [sys.executable, "main.py", "sample.txt", "-n", "2"],
        cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert result.returncode == 0
    assert "Total words" in result.stdout
