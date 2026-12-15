# Copyright (c) QuantCo 2026
# SPDX-License-Identifier: BSD-3-Clause
"""Print the latest section of 'CHANGELOG.md' formatted for a GitHub release."""

import argparse
import re
from pathlib import Path

CHANGELOG = Path(__file__).parents[2] / "CHANGELOG.md"

# mkdocstrings cross-references: '[identifier][]' or '[title][identifier]'
CROSS_REF = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")

# HTML comments are not rendered in GitHub release descriptions.
HEADER = (
    "<!-- Auto-generated from CHANGELOG.md by .github/workflows/release-draft.yml;"
    " overwritten on every push to main. -->"
)


def as_code(match: re.Match[str]) -> str:
    title = match.group(1)
    return title if title.startswith("`") else f"`{title}`"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        action="store_true",
        help="print the version of the latest section instead of its notes",
    )
    args = parser.parse_args()

    latest = CHANGELOG.read_text().split("\n## ")[1]
    heading, _, body = latest.partition("\n")
    if args.version:
        print(heading.split()[0])
    else:
        print(HEADER)
        print(CROSS_REF.sub(as_code, body).strip())


if __name__ == "__main__":
    main()
