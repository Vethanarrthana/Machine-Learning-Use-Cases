"""Print the Python version and the versions of the key packages.

Run inside your activated virtual environment:  python env_check.py
Exit code 0 = environment looks right, 1 = something is missing.
"""

import platform
import sys
from importlib import metadata

MIN_PYTHON = (3, 10)
KEY_PACKAGES = ["pytest"]


def package_version(name: str):
    """Return the installed version of a package, or None."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main() -> int:
    """Print the report and return an exit code."""
    problems = []
    print(f"Python version : {platform.python_version()}")
    print(f"Python path    : {sys.executable}")
    print(f"Platform       : {platform.platform()}")

    in_venv = sys.prefix != sys.base_prefix
    print(f"Virtual env    : {'active' if in_venv else 'NOT active'}")
    if not in_venv:
        problems.append("virtual environment is not active")
    if sys.version_info[:2] < MIN_PYTHON:
        problems.append("Python %d.%d or newer is required" % MIN_PYTHON)

    print("Key packages:")
    for name in KEY_PACKAGES:
        version = package_version(name)
        print(f"  {name:<10} {version or 'NOT INSTALLED'}")
        if version is None:
            problems.append(f"{name} is not installed")

    if problems:
        print("\nProblems found:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nEnvironment OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
