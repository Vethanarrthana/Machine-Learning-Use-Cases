"""Reading text files safely, with clear error messages."""

from pathlib import Path
from typing import Union

from .errors import EmptyInputError, InvalidInputError, MissingFileError


def read_text_file(path: Union[str, Path]) -> str:
    """Return the text inside a UTF-8 file.

    Raises:
        MissingFileError: the path does not exist.
        InvalidInputError: not a file, not readable, or not UTF-8 text.
        EmptyInputError: the file is empty or only whitespace.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise MissingFileError(f"File not found: {path}")
    if not file_path.is_file():
        raise InvalidInputError(f"Not a regular file: {path}")
    try:
        text = file_path.read_text(encoding="utf-8-sig")  # also drops a BOM
    except UnicodeDecodeError as exc:
        raise InvalidInputError(
            f"File is not valid UTF-8 text: {path}") from exc
    except OSError as exc:
        raise InvalidInputError(f"Cannot read {path}: {exc.strerror}") from exc
    if not text.strip():
        raise EmptyInputError(f"File is empty or only whitespace: {path}")
    return text
