"""Copy main's README to every remote branch without merging branch code."""

import os
from pathlib import Path
import subprocess
import tempfile


def git(*args, env=None):
    return subprocess.check_output(["git", *args], text=True, env=env).strip()


def sync():
    git("fetch", "--prune", "origin", "+refs/heads/*:refs/remotes/origin/*")
    main = git("rev-parse", "refs/remotes/origin/main")
    if main != git("rev-parse", "refs/remotes/origin/v1.4"):
        print("Waiting for main to match v1.4.")
        return
    readme = git("rev-parse", f"{main}:README.md")
    branches = git("for-each-ref", "--format=%(refname:strip=3)",
                   "refs/remotes/origin/").splitlines()
    updates = []
    for branch in branches:
        if branch in {"HEAD", "main", "v1.4"} or branch.startswith("backup/"):
            continue
        parent = git("rev-parse", f"refs/remotes/origin/{branch}")
        current = git("ls-tree", parent, "--", "README.md")
        if current.startswith(f"100644 blob {readme}\t"):
            continue
        with tempfile.TemporaryDirectory(prefix="sync-readme-") as directory:
            env = {**os.environ, "GIT_INDEX_FILE": str(Path(directory) / "index")}
            git("read-tree", parent, env=env)
            git("update-index", "--add", "--cacheinfo", f"100644,{readme},README.md", env=env)
            tree = git("write-tree", env=env)
        commit = git("commit-tree", tree, "-p", parent, "-m",
                     f"Sync README from main ({main[:12]})")
        changed = git("diff-tree", "--no-commit-id", "--name-only", "-r", commit)
        if changed != "README.md":
            raise RuntimeError(f"Unexpected changes for {branch}: {changed}")
        updates.append(f"{commit}:refs/heads/{branch}")
        print(f"Syncing README: {branch}", flush=True)
    if updates:
        # A concurrent branch update rejects the entire push; no history is forced.
        git("push", "--atomic", "origin", *updates)
    else:
        print("All branch READMEs already match main.")


if __name__ == "__main__":
    sync()
