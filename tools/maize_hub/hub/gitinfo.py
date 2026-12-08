"""Git, kept behind the hub so nobody has to type it. Read-only except sync(), which is explicit about what it does."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, List, Optional


def _git(repo: Path, *args: str, check: bool = True) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def is_repo(repo: Path) -> bool:
    return subprocess.run(["git", "-C", str(repo), "rev-parse"], capture_output=True).returncode == 0


def snapshot(repo: Path) -> Dict:
    """What code produced a run: commit, branch, remote, and every uncommitted change (as a patch)."""
    if not is_repo(repo):
        return {"git": False}
    status = _git(repo, "status", "--porcelain")
    untracked = [l[3:] for l in status.splitlines() if l.startswith("??")]
    return {
        "git": True,
        "commit": _git(repo, "rev-parse", "HEAD"),
        "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        "remote": _git(repo, "remote", "get-url", "origin", check=False),
        "dirty": bool(status),
        "n_changed": sum(1 for l in status.splitlines() if not l.startswith("??")),
        "untracked": untracked[:200],
        "patch": _git(repo, "diff", "HEAD", check=False),
    }


def ahead_behind(repo: Path) -> Optional[List[int]]:
    up = _git(repo, "rev-parse", "--abbrev-ref", "@{u}", check=False)
    if not up:
        return None
    out = _git(repo, "rev-list", "--left-right", "--count", f"HEAD...{up}")
    a, b = out.split()
    return [int(a), int(b)]


def sync(repo: Path, message: Optional[str], allow_main: bool, log=print) -> None:
    """Fetch; commit everything if a message is given (never on main/master unless allowed); rebase on the remote;
    push. Stops and explains on any conflict rather than guessing."""
    branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    log(f"repo {repo} on branch {branch}")
    _git(repo, "fetch", "--prune")
    if message:
        if branch in ("main", "master") and not allow_main:
            raise RuntimeError("you are on the main branch. Start your own with `hub branch <name>`, "
                               "or pass --allow-main if you really mean to commit to main.")
        _git(repo, "add", "-A")
        if _git(repo, "diff", "--cached", "--name-only"):
            _git(repo, "commit", "-m", message)
            log(f"committed: {message}")
        else:
            log("nothing to commit")
    ab = ahead_behind(repo)
    if ab is None:
        _git(repo, "push", "-u", "origin", branch)
        log(f"pushed new branch {branch} to origin")
        return
    ahead, behind = ab
    if behind:
        r = subprocess.run(["git", "-C", str(repo), "pull", "--rebase", "--autostash"], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("pulling the other person's changes hit a conflict. Nothing was pushed. "
                               f"Ask Claude or run `git status` in {repo}.\n{r.stderr.strip()}")
        log(f"pulled {behind} commit(s)")
    if ahead:
        _git(repo, "push")
        log(f"pushed {ahead} commit(s)")
    if not ahead and not behind:
        log("code already up to date")


def new_branch(repo: Path, user: str, name: str) -> str:
    b = f"exp/{user}/{name}"
    _git(repo, "switch", "-c", b)
    return b
