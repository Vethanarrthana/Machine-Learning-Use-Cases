"""Command-line interface for the text-statistics tool."""

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from . import __version__
from .analyzer import analyze_text
from .errors import TextStatsError
from .fileio import read_text_file


def positive_int(value: str) -> int:
    """argparse type: a whole number that is at least 1."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' is not a whole number")
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Word count, top words and average word length.")
    parser.add_argument("file", help="text file to analyse, or - for stdin")
    parser.add_argument("-n", "--top", type=positive_int, default=5,
                        help="how many top words to show (default: 5)")
    parser.add_argument("--exclude-stopwords", action="store_true",
                        help="ignore common words like 'the' in the top list")
    parser.add_argument("--json", action="store_true",
                        help="print the result as JSON")
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {__version__}")
    return parser


def format_report(source: str, stats: Dict[str, Any]) -> str:
    """Turn the statistics into readable text."""
    lines: List[str] = [
        f"File            : {source}",
        f"Total words     : {stats['total_words']}",
        f"Unique words    : {stats['unique_words']}",
        f"Average length  : {stats['average_word_length']} characters",
        f"Longest word    : {stats['longest_word']}",
        "Top words:",
    ]
    for rank, (word, count) in enumerate(stats["top_words"], start=1):
        lines.append(f"  {rank}. {word:<12} {count}")
    return "\n".join(lines)


def format_json(source: str, stats: Dict[str, Any]) -> str:
    """Turn the statistics into a JSON string."""
    data = dict(stats, source=source)
    data["top_words"] = [{"word": w, "count": c}
                         for w, c in stats["top_words"]]
    return json.dumps(data, indent=2, ensure_ascii=False)


def main(argv: Optional[List[str]] = None) -> int:
    """Run the tool. Returns 0 on success, 1 on a handled error."""
    args = build_parser().parse_args(argv)
    try:
        text = sys.stdin.read() if args.file == "-" \
            else read_text_file(args.file)
        stats = analyze_text(text, args.top, args.exclude_stopwords)
    except TextStatsError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    source = "<stdin>" if args.file == "-" else args.file
    print(format_json(source, stats) if args.json
          else format_report(source, stats))
    return 0
