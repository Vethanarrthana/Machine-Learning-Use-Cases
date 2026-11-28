"""Custom exceptions, so the command line can show clear messages."""


class TextStatsError(Exception):
    """Base class for every error this tool raises on purpose."""


class MissingFileError(TextStatsError):
    """The input file does not exist."""


class EmptyInputError(TextStatsError):
    """The input is empty, blank, or contains no words."""


class InvalidInputError(TextStatsError):
    """The input or an option is not usable (bad type, bad encoding...)."""
