# textstats - a reproducible text-statistics command-line tool

Counts words, finds the most common words and computes the average word
length of a text file. The project is deliberately small: its real purpose is
to show a **reproducible setup** (one set of steps works on a clean computer)
and **responsible AI-assisted coding** (see `AI_ASSIST_LOG.md`).

## Project structure
```text
textstats-project/
├── main.py               # main script (entry point)
├── env_check.py          # prints Python + key package versions
├── requirements.txt      # pinned dependencies
├── pytest.ini            # tells pytest where the code lives
├── sample.txt            # small input file for the examples
├── .gitignore
├── AI_ASSIST_LOG.md      # AI prompts, what changed, how verified + responsible-use note
├── src/textstats/        # the package
│   ├── analyzer.py       #   word splitting and statistics
│   ├── fileio.py         #   safe file reading
│   ├── cli.py            #   argparse command line
│   └── errors.py         #   custom exceptions
└── tests/                # pytest tests (27)
```

## Setup (clean computer)
You need **Python 3.10 or newer** (tested with 3.12). Run these from the
project folder.

**1. Create a virtual environment**
```bash
python -m venv .venv          # on macOS/Linux you may need: python3 -m venv .venv
```

**2. Activate it**
| System | Command |
|---|---|
| macOS / Linux | `source .venv/bin/activate` |
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows cmd | `.venv\Scripts\activate.bat` |

(PowerShell may block scripts. If so run
`Set-ExecutionPolicy -Scope Process Bypass` once, then activate again.)
Your prompt should now start with `(.venv)`. In VS Code, press
`Ctrl+Shift+P` -> "Python: Select Interpreter" -> choose the `.venv` one.

**3. Install the pinned packages**
```bash
pip install -r requirements.txt
```

**4. Check the environment**
```bash
python env_check.py
```
Expected output (versions match `requirements.txt`; the path will differ on
your machine):
```text
Python version : 3.12.3
Python path    : /path/to/textstats-project/.venv/bin/python
Platform       : Linux-6.18.44-fc-v880-x86_64-with-glibc2.39
Virtual env    : active
Key packages:
  pytest     9.2.0

Environment OK.
```
If it prints `Problems found`, fix those first (usually the virtual
environment is not activated).

## How to run
```bash
python main.py sample.txt                       # default: top 5 words
python main.py sample.txt -n 3                  # top 3 words
python main.py sample.txt --exclude-stopwords   # ignore words like "the"
python main.py sample.txt --json                # machine-readable output
echo "to be or not to be" | python main.py -    # read from stdin
python main.py --help
```
| Option | Meaning |
|---|---|
| `file` | text file to analyse, or `-` to read from stdin |
| `-n`, `--top` | how many top words to show (whole number, 1 or more; default 5) |
| `--exclude-stopwords` | leave common words (the, a, and...) out of the top list |
| `--json` | print JSON instead of text |
| `--version` | print the tool version |

What counts as a word: letters or digits in any language, optionally joined
by an inner apostrophe or hyphen (`don't`, `well-known`). Punctuation and
stand-alone dashes are ignored, and everything is lower-cased. Word length
counts every character in the word.

## Sample output
`python main.py sample.txt`
```text
File            : sample.txt
Total words     : 74
Unique words    : 61
Average length  : 4.58 characters
Longest word    : reproducible
Top words:
  1. the          6
  2. a            5
  3. and          2
  4. assistant    2
  5. be           2
```
`python main.py sample.txt -n 3 --exclude-stopwords`
```text
File            : sample.txt
Total words     : 74
Unique words    : 61
Average length  : 4.58 characters
Longest word    : reproducible
Top words:
  1. assistant    2
  2. able         1
  3. ai           1
```
`python main.py sample.txt -n 2 --json`
```json
{
  "total_words": 74,
  "unique_words": 61,
  "average_word_length": 4.58,
  "longest_word": "reproducible",
  "top_words": [
    {
      "word": "the",
      "count": 6
    },
    {
      "word": "a",
      "count": 5
    }
  ],
  "source": "sample.txt"
}
```

## Error handling
The tool prints a clear message to stderr and exits with a code instead of
showing a traceback.

| Situation | Message | Exit code |
|---|---|---|
| File does not exist | `Error: File not found: missing.txt` | 1 |
| File is empty / only spaces | `Error: File is empty or only whitespace: empty.txt` | 1 |
| Text has no words (e.g. only `!!!`) | `Error: the text contains no words` | 1 |
| Path is a folder | `Error: Not a regular file: <path>` | 1 |
| File is not UTF-8 text | `Error: File is not valid UTF-8 text: <path>` | 1 |
| `-n 0`, `-n abc` | `main.py: error: argument -n/--top: must be 1 or more` | 2 |

## Run the tests
With the virtual environment active:
```bash
python -m pytest -v
```
Expected ending:
```text
...........................                                              [100%]
27 passed in 0.08s
```
The 27 tests cover normal input, empty/blank input, invalid input, a missing
file, a non-UTF-8 file, JSON output, stdin, the exit codes, and a full
end-to-end run of `main.py` exactly as a user would run it.

## Design notes
- **Standard library only.** The tool needs no third-party packages; `pytest`
  is the only dependency, and it is pinned (with its own dependencies) so the
  same versions install everywhere.
- **Separation of concerns.** `analyzer.py` has no file or command-line code,
  so it is easy to test; `cli.py` only turns user input into function calls
  and errors into messages.
- **Deterministic output.** Ties in the top-words list are broken
  alphabetically, so the same input always gives the same result.

## AI assistance and responsible use
See `AI_ASSIST_LOG.md` for the prompts used, what the assistant produced,
what was changed or rejected and why, how each result was verified, and a
short note on what must never be pasted into an assistant.
