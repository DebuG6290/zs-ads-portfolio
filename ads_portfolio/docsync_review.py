"""Suggest existing documentation sections to review for a Git code change."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

from .docsync_eval import BM25Index, parse_sections, query_from_diff, ranking

EXCLUDED_SOURCE_DIRS = {"docs", "examples", "tests"}


def git(repo, *args):
    try:
        result = subprocess.run(
            ["git", "--no-pager", "--literal-pathspecs", "-C", str(repo), *args],
            capture_output=True, check=True,
        )
    except subprocess.CalledProcessError as error:
        raise ValueError(error.stderr.decode("utf-8", errors="replace").strip()) from error
    return result.stdout.decode("utf-8", errors="replace")


def collect_code_changes(repo, base, head, prefixes):
    paths = git(repo, "diff", "--no-renames", "--name-only", "-z", base, head).split("\0")
    changes = []
    for path in paths:
        if not path.endswith(".py"):
            continue
        if prefixes:
            if not any(path.startswith(prefix) for prefix in prefixes):
                continue
        elif EXCLUDED_SOURCE_DIRS.intersection(Path(path).parts[:-1]):
            continue
        diff = git(repo, "diff", "--no-color", "--no-renames", "--no-textconv",
                   "--no-ext-diff", "--unified=2", base, head, "--", path)
        hunks = [
            line for line in diff.splitlines()
            if line.startswith("@@")
            or (line.startswith(("+", "-")) and not line.startswith(("+++", "---")))
        ][:120]
        if hunks:
            changes.append({"path": path, "hunks": hunks})
    return changes


def review_changes(repo, base_ref, head_ref, docs_prefix="docs", source_prefixes=(), limit=5):
    if limit < 1:
        raise ValueError("Section limit must be positive")
    base = git(repo, "rev-parse", "--verify", "--end-of-options", f"{base_ref}^{{commit}}").strip()
    head = git(repo, "rev-parse", "--verify", "--end-of-options", f"{head_ref}^{{commit}}").strip()
    source_prefixes = tuple(prefix.rstrip("/") + "/" for prefix in source_prefixes)
    changes = collect_code_changes(repo, base, head, source_prefixes)
    if not changes:
        raise ValueError("No Python source changes found for the requested commits and prefixes")
    query, _ = query_from_diff(changes)
    prefix = docs_prefix.strip("/")
    paths = git(repo, "ls-tree", "-r", "-z", "--name-only", base).split("\0")
    sections = []
    for path in paths:
        if not path.lower().endswith(".md") or (prefix and not path.startswith(prefix + "/")):
            continue
        if Path(path).name.lower() in {"release-notes.md", "contributing.md", "code_of_conduct.md"}:
            continue
        sections.extend(parse_sections(path, git(repo, "show", f"{base}:{path}")))
    if not sections:
        raise ValueError("No Markdown documentation found in the base commit and requested directory")
    index = BM25Index([f"{section.path} {section.text}" for section in sections])
    scores = index.score(query)
    recommendations = [
        {
            "rank": rank, "section_id": sections[position].section_id,
            "file": sections[position].path, "heading": sections[position].heading,
            "start_line": sections[position].start_line + 1,
            "end_line": sections[position].end_line,
            "bm25_score": float(scores[position]),
        }
        for rank, position in enumerate(ranking(scores)[:limit], 1) if scores[position] > 0
    ]
    return {
        "base_commit": base, "head_commit": head,
        "changed_source_files": len(changes), "indexed_sections": len(sections),
        "recommendations": recommendations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--base", required=True, help="Commit containing the pre-change docs")
    parser.add_argument("--head", required=True, help="Commit containing the source change")
    parser.add_argument("--docs-prefix", default="docs", help="Markdown directory in the base commit")
    parser.add_argument("--source-prefix", action="append", default=[], help="Python package directory")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = review_changes(args.repo, args.base, args.head, args.docs_prefix,
                                args.source_prefix, args.limit)
    except ValueError as error:
        parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["rank", "section_id", "file", "heading", "start_line", "end_line", "bm25_score"]
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(result["recommendations"])
    summary = {**result, "output": str(args.out)}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
