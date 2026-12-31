"""Publish reviewed commits on main, without staging files or rewriting history."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

REPO = "jindongli-Ai/Hyper-JEPA"
TARGETS = {p + REPO + suffix for p in ("https://github.com/", "git@github.com:")
           for suffix in ("", ".git")}
TOP = {".gitattributes", ".gitignore", ".githooks/post-commit", "AGENTS.md",
       "README.md", "CHANGELOG.md", "fetch.py", "progress_pilot.py", "pilot_results.csv"}
PUBLIC = re.compile(r"(?:engine|tools)/[\w-]+\.(?:py|sh)|docs/[\w-]+\.md")
PRIVATE = re.compile(
    r"-{5}BEGIN [^-\n]*PRIVATE KEY|github_pat_\w{20,}|gh[pousr]_\w{20,}|"
    r"ssh-(?:rsa|ed25519) AAAA|(?:/Users/|[a-z]:[\\/]Users[\\/]|/home/)[\w.-]+|"
    r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)|"
    r"(?i:\b(?:api_key|token|password|secret)\s*=\s*['\"][^'\"]{8,}['\"])"
)


def git(*args):
    out = subprocess.check_output(["git", *args], timeout=30)
    return out.decode("utf8").rstrip("\n")


def check_commit(rev):
    parents = git("rev-list", "--parents", "-n1", rev).split()
    if len(parents) != 2:
        raise ValueError("Review merges or changes of history manually")
    changed = git("diff-tree", "--no-commit-id", "-r", "--no-renames",
                  "--name-only", "-z", parents[1], rev)
    for path in changed.split("\0"):
        if not path:
            continue
        if path not in TOP and not PUBLIC.fullmatch(path):
            raise ValueError("Review non-standard path locally before publishing")
        item = git("ls-tree", "-z", rev, "--", path)
        if not item:  # deletion
            continue
        mode, kind, oid = item.split("\t", 1)[0].split()
        if kind != "blob" or mode not in ("100644", "100755") or int(git("cat-file", "-s", oid)) > 524288:
            raise ValueError(f"Review large file, link or object at {path}")
        text = git("cat-file", "blob", oid)
        if "\0" in text or PRIVATE.search(text):
            raise ValueError(f"Review binary content or private details in {path}")
    if PRIVATE.search(git("log", "-1", "--format=%B", rev)):
        raise ValueError("Review commit message for private details")


def run(check=False):
    if git("branch", "--show-current") != "main":
        return "Skipped. Only main is enabled."
    if any(Path(git("rev-parse", "--git-path", name)).exists()
           for name in ("rebase-apply", "rebase-merge", "sequencer")):
        return "Skipped during history editing."
    if git("remote", "get-url", "--push", "--all", "origin") not in TARGETS:
        raise ValueError("Expected a single push URL for " + REPO)
    head = git("rev-parse", "HEAD")
    base = git("rev-parse", "--verify", "refs/remotes/origin/main")
    if head == base:
        return f"No outgoing commits against local origin/main ({head[:12]})."
    git("merge-base", "--is-ancestor", base, head)
    commits = git("rev-list", "--reverse", f"{base}..{head}").splitlines()
    for revision in commits:
        check_commit(revision)
    if check:
        return f"Checked {len(commits)} outgoing commit(s) through {head[:12]}. No network access."
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="Never")
    subprocess.run(["git", "push", "--no-force", "--no-follow-tags", "--recurse-submodules=no",
                    "origin", f"{head}:refs/heads/main"], env=env, check=True, timeout=90)
    if git("rev-parse", "refs/remotes/origin/main") != head:
        raise ValueError("Push returned success but tracking ref differs. Check GitHub.")
    return f"Pushed {head[:12]} to {REPO}."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Offline readiness check")
    try:
        print(run(parser.parse_args().check))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Hyper-JEPA sync unconfirmed. Your local commit remains intact. {exc}\n"
              "See docs/HANDOFF.md and verify GitHub main before changing machines.", file=sys.stderr)
        sys.exit(1)
