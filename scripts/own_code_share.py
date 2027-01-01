"""Count how many lines still come from huggingface/speech-to-speech. See docs/OWN_CODE_PLAN.md.

Usage: python scripts/own_code_share.py [--files]
"""

import argparse
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

FORK_POINT = "99907c8ce393409ddf1fbc0287c89c2a8a2364ec"


def git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], capture_output=True, check=True).stdout.decode("utf-8", "replace")


def count(path: str, our_commits: set[str]) -> tuple[int, int]:
    """Lines of the committed file that are theirs and ours, without empty ones."""
    theirs = ours = 0
    commit = ""
    for line in git("blame", "-w", "-M", "-C", "-C", "--line-porcelain", "HEAD", "--", path).split("\n"):
        if re.match(r"[0-9a-f]{40} ", line):
            commit = line[:40]
        elif line.startswith("\t") and line.strip():
            if commit in our_commits:
                ours += 1
            else:
                theirs += 1
    return theirs, ours


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", action="store_true", help="also list every file with original lines")
    show_files = parser.parse_args().files

    if git("rev-parse", "--is-shallow-repository").strip() == "true":
        raise SystemExit("This needs the full history: run `git fetch --unshallow` first.")
    os.chdir(git("rev-parse", "--show-toplevel").strip())
    our_commits = set(git("rev-list", f"{FORK_POINT}..HEAD").split())

    for folder in ("src", "tests", "scripts"):
        listed = git("ls-tree", "-r", "-z", "--name-only", "HEAD", folder).split("\0")
        paths = [path for path in listed if path.endswith(".py")]
        with ThreadPoolExecutor(6) as pool:
            counts = dict(zip(paths, pool.map(lambda path: count(path, our_commits), paths)))
        if show_files:
            for path, (theirs, ours) in sorted(counts.items(), key=lambda entry: -entry[1][0]):
                if theirs:
                    print(f"{theirs:6} of {theirs + ours:5}  {path}")
        theirs = sum(entry[0] for entry in counts.values())
        total = theirs + sum(entry[1] for entry in counts.values())
        print(f"{folder}: {theirs} of {total} lines are original ({100 * theirs / max(total, 1):.1f}%)\n")


if __name__ == "__main__":
    main()
