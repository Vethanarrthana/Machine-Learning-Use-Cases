# Use case

A new team member must be able to run your project on a clean computer with one set of instructions. Create a small, reproducible Python project (a command-line text-statistics tool: word count, top words, average word length) and document how an AI coding assistant helped you.

# Your solution must have

A project structure with a src or package folder, a main script, a tests folder and a .gitignore.

A pinned requirements.txt (or environment.yml / pyproject.toml) and clear steps to create and activate a virtual environment, with an env_check.py script that prints the Python version and the versions of the key packages.

The working tool, with a command-line interface (argparse or similar), input validation and clear error messages for a missing or empty file.

At least 5 tests with pytest (or assert-based) covering normal, empty and invalid input.

An AI_ASSIST_LOG.md that records at least 3 prompts you gave an AI coding assistant (GitHub Copilot or any other), what it produced, what you changed or rejected and why, and how you verified the result.

A short responsible-use note: what you would never paste into an assistant (secrets, customer data) and how you check generated code.

A README with setup, how to run, how to run the tests and a sample output.

# AI Assist Log

**Assistant used:** Claude (Anthropic), in a chat window, in one working
session on 28 Nov 2026.
**Rule I followed:** the assistant drafts, I decide. Nothing went into the
project until I had read it, run it and tested it myself.

---

## Entry 1 - Core statistics functions

**Prompt (summary):** "Write the core of a text-statistics tool: count words,
find the top N words and compute the average word length. Keep it simple."

**What it produced:** A first idea of splitting text with `text.split()` and
stripping punctuation from each piece, then counting with `Counter`.

**What I changed or rejected, and why:**
- I tested the split-and-strip idea on a tricky sentence before accepting it.
  Result: `Hello,world!` became **one** word (`hello,world`) and a stand-alone
  dash `—` was counted as a **word**. Both would give wrong word counts, so I
  rejected it.
- Replaced it with a regular expression `[^\W_]+(?:['’-][^\W_]+)*`: letters
  and digits in any language, with inner apostrophes/hyphens kept (`don't`,
  `well-known`) and all other punctuation ignored.
- `Counter.most_common()` breaks ties by first appearance, so the same words in
  a different order could give a different top list. I sort by
  `(-count, word)` so the output is always the same.

**How I verified:** Tests `test_tokenize_separates_words_joined_by_punctuation`,
`test_tokenize_ignores_stand_alone_dashes_and_symbols`,
`test_top_words_orders_by_count_then_alphabetically`; plus a manual run on
`Café naïve café ÉCOLE école` (accents handled, `café` and `école` each
counted twice).

---

## Entry 2 - Command-line interface and validation

**Prompt (summary):** "Add an argparse command line with input validation and
clear error messages for a missing or empty file."

**What it produced:** `cli.py` with `argparse`, a `positive_int` check for
`--top`, custom exception classes, and a `main()` that prints
`Error: ...` to stderr and returns exit code 1 instead of crashing.

**What I changed or rejected, and why:**
- I kept the design (errors become messages, not tracebacks) but probed it
  with 12 awkward inputs: missing file, empty file, whitespace-only file, a
  file with only `!!!`, a folder, invalid bytes, a BOM file, empty stdin,
  `-n 0`, `-n abc`. All gave a clear message and the right exit code.
- The report header read **"Top 1 words:"** for `-n 1`. I changed it to
  "Top words:".
- **A mistake in my own testing:** my first "binary file" and "BOM file"
  probes seemed to *succeed* and printed odd words like `xbfhello`. The cause
  was my shell's `printf` not understanding `\xff` escapes, so the files
  contained literal text, not real bytes. I noticed from the odd output,
  recreated both files with Python (`write_bytes`), and re-ran: the non-UTF-8
  file now correctly errors, and the BOM is removed (`hello`, not
  `\ufeffhello`). Lesson: check that a test input is really what I think it is.

**How I verified:** The probes above, then tests in `tests/test_cli.py`
(`missing`, `empty`, invalid `--top`, JSON validity, stdin, exit codes) and
`tests/test_fileio.py` (missing, empty, whitespace-only, folder, non-UTF-8,
BOM).

---

## Entry 3 - Tests and a reproducible environment

**Prompt (summary):** "Write pytest tests for normal, empty and invalid input,
and make the setup reproducible: pinned requirements, an `env_check.py`, and
clear virtual-environment steps."

**What it produced:** 27 pytest tests, an `env_check.py`, a `requirements.txt`,
`pytest.ini`, and `.gitignore`.

**What I changed or rejected, and why:**
- I did **not** trust version numbers written from the assistant's memory,
  because remembered versions can be out of date or wrong. I created a fresh
  virtual environment, installed `pytest`, and copied the real versions from
  `pip freeze` (pytest 9.2.0 and its four dependencies) into
  `requirements.txt`.
- That install showed pytest 9 needs **Python 3.10+**, so the README and
  `env_check.py` require 3.10, and I added the Windows-only `colorama` line
  with a platform marker.
- I used real temporary files (`tmp_path`) in the tests instead of mocking
  the file system: simpler, and it tests the real behaviour.
- **Another slip:** my first `mkdir -p {src/textstats,tests}` created a folder
  literally named `{src` because that shell does not expand braces, and the
  source files failed to write. `ls` showed the odd folder; I removed it,
  made the folders properly and re-created the files.

**How I verified:** I copied the project to a new folder, built a **brand-new
virtual environment**, ran only `pip install -r requirements.txt`, then ran
`python env_check.py` ("Environment OK") and `python -m pytest -v`
(**27 passed**). `flake8` reported no problems.

---

## Entry 4 - README and sample output

**Prompt (summary):** "Write a README with setup, how to run, how to run the
tests and a sample output."

**What it produced:** The README structure, setup steps for macOS/Linux and
Windows, an options table and an error table.

**What I changed or rejected, and why:**
- The assessment is marked without running the code, so the sample outputs
  must be real. I did not type them: I captured the output of each command in
  the clean environment and inserted it into the README with a script.
- I added the Windows PowerShell execution-policy tip because that is a
  common first-time failure when activating a virtual environment.

**How I verified:** Re-read each README command and ran it from the clean
environment; the README output blocks are copies of that real output.

---

## How I check AI-generated code

1. **Read every line** and make sure I can explain it. If I cannot, I rewrite
   it or ask the assistant to explain it before keeping it.
2. **Run it on bad input, not just good input**: empty, blank, huge, wrong
   encoding, wrong type, missing file.
3. **Write tests** for each behaviour, and run them in a clean environment so
   they do not pass only because of something on my own machine.
4. **Verify packages and versions myself** (`pip install`, `pip freeze`).
   Assistants can invent a package name or a version number.
5. **Run a linter** (`flake8`) and look for unsafe patterns: `eval`,
   `shell=True`, hard-coded passwords, writing to unexpected places.
6. **Do not copy blindly:** I keep this log so it is clear what the assistant
   drafted and what I decided.

## Responsible-use note: what I never paste into an assistant

- **Secrets:** passwords, API keys, access tokens, private keys, the contents
  of a `.env` file, database connection strings. (`.gitignore` also keeps
  `.env` out of version control.)
- **Customer or personal data:** names, emails, phone numbers, ID numbers,
  addresses, health or financial records, real support tickets.
- **Private or confidential material:** a company's unreleased source code,
  anything under an NDA, other people's coursework or exam answers.
- **What I do instead:** replace real values with dummy ones (`API_KEY=xxxx`),
  use invented sample data (`sample.txt` is written for this project), and
  describe a problem in words rather than pasting the sensitive file.
- If something sensitive is pasted by accident, I treat it as exposed: rotate
  the secret and tell the people responsible.
