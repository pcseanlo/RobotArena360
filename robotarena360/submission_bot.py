"""Check new leaderboard submissions and comment the result on their pull request.

    python -m robotarena360.submission_bot [--pr N] [--dry-run]

Runs hourly from .github/workflows/review-submissions.yml. For every open pull request on the
submissions dataset whose latest commit it has not checked yet, it downloads the package, runs
``ra360 submit --verify`` on it, and comments what that printed. It never merges, closes or edits
anything: a maintainer decides, and its token should not allow more than reading and commenting.

Submissions are untrusted. The check runs in a separate process without the token, so that a
damaged or hostile file ends that one check and not the bot.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from robotarena360 import paths as ra_paths
from robotarena360 import provenance
from robotarena360 import submission

PASSED, FAILED, CRASHED = "passed", "needs changes", "could not finish"
NEXT = {
    PASSED: "The package is complete and its scores are reproduced from the recorded trajectories. This does not "
            "show that the trajectories came from the simulator. A maintainer reviews the submission next.",
    FAILED: "Please fix what is listed as ERROR (see docs/SUBMITTING.md in the RobotArena360 repository). Then "
            "either update this pull request, which is checked again automatically, or submit again and close it.",
    CRASHED: "The check stopped before reaching a result. A maintainer will look into it.",
}
MAX_FILES = 1000
MAX_BYTES = 6e9            # 120 episodes with videos are about 2.5 GB
MAX_OTHER_BYTES = 5e6      # a file that is neither a trajectory nor a video
MAX_OUTPUT = 12000         # characters of checker output in a comment
CHECK_TIMEOUT_S = 20 * 60
SCORING_FILES = ["*/alignment/operation_surface_plane_fit.json", "*/metadata/*.json", "*/metadata/*.txt"]


class Rejected(Exception):
    """The pull request is not a submission; the message goes into the comment."""


def _signature(sha: str) -> str:
    return f"ra360 review of commit `{sha}`"


def _headline(verdict: str) -> str:
    return f"**Automatic check: {verdict}**"


def earlier_verdict(details, sha: str, bot: str) -> str | None:
    """The bot's own verdict on this commit; anybody can post a comment that looks like one."""
    for event in reversed(details.events):
        text = getattr(event, "content", None) or ""
        if event.author == bot and _signature(sha) in text:
            return next((v for v in NEXT if text.startswith(_headline(v))), None)
    return None


def _tree(api, repo: str, revision: str) -> dict:
    items = api.list_repo_tree(repo, revision=revision, recursive=True, repo_type="dataset")
    return {item.path: item for item in items if hasattr(item, "blob_id")}  # folders have none


def submitted_folder(api, repo: str, head: str) -> str:
    """The one new folder ``submissions/<name>`` a pull request adds, checked before downloading it."""
    main = {commit.commit_id for commit in api.list_repo_commits(repo, repo_type="dataset")}
    history = api.list_repo_commits(repo, revision=head, repo_type="dataset")
    base = next((commit.commit_id for commit in history if commit.commit_id in main), None)
    if base is None:
        raise Rejected("this pull request shares no history with the main branch")
    before, after = _tree(api, repo, base), _tree(api, repo, head)
    changed = sorted(p for p in before if p not in after or after[p].blob_id != before[p].blob_id)
    if changed:
        raise Rejected(f"a submission may not change or delete existing files: {submission._some(changed)}")
    added = {path: item for path, item in after.items() if path not in before}
    folders = sorted({"/".join(path.split("/")[:2]) for path in added})
    if len(folders) != 1 or not all(path.startswith("submissions/") and path.count("/") >= 2 for path in added):
        raise Rejected("a submission adds exactly one folder submissions/<name>/ and nothing else; this one adds: "
                       f"{submission._some(folders) or 'nothing'}")
    if any(path.startswith(folders[0] + "/") for path in before):
        raise Rejected(f"{folders[0]} already exists")
    total = sum(item.size for item in added.values())
    if len(added) > MAX_FILES or total > MAX_BYTES:
        raise Rejected(f"too large to check: {len(added)} files, {total / 1e9:.1f} GB "
                       f"(limits: {MAX_FILES} files, {MAX_BYTES / 1e9:.0f} GB)")
    large = sorted(p for p, item in added.items() if not p.endswith((".npz", ".mp4")) and item.size > MAX_OTHER_BYTES)
    if large:
        raise Rejected(f"unexpectedly large: {submission._some(large)}")
    return folders[0]


def run_check(package: Path, assets_root: Path, accepted: Path) -> tuple[str, str]:
    """(verdict, printed output) of ``ra360 submit --verify``."""
    env = {key: value for key, value in os.environ.items() if "TOKEN" not in key}
    command = [sys.executable, "-m", "robotarena360.cli", "submit", str(package), "--verify",
               "--accepted", str(accepted), "--assets-root", str(assets_root)]
    try:
        done = subprocess.run(command, cwd=ra_paths.REPO_ROOT, env=env, timeout=CHECK_TIMEOUT_S,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    except subprocess.TimeoutExpired:
        return CRASHED, f"no result after {CHECK_TIMEOUT_S // 60} minutes"
    output = "\n".join(line for line in done.stdout.splitlines() if not line.startswith("[submit] re-scored")).strip()
    if done.returncode == 0:
        return PASSED, output
    # An uncaught exception also exits with 1, but without the closing line of a finished check.
    if done.returncode == 2 or (done.returncode == 1 and output.splitlines()[-1:] and
                                output.splitlines()[-1].startswith("[submit] ")):
        return FAILED, output
    return CRASHED, f"{output}\nexit code {done.returncode}"


def comment_text(verdict: str, output: str, sha: str) -> str:
    output = submission.scrub(output).replace("```", "'''")  # submitters choose some of this text
    if len(output) > MAX_OUTPUT:
        output = f"{output[:MAX_OUTPUT]}\n[...]\n{output.splitlines()[-1][:200]}"
    commit = (provenance.git_state(ra_paths.__file__)["commit"] or "unknown")[:12]
    return (f"{_headline(verdict)}\n\n{NEXT[verdict]}\n\n```text\n{output}\n```\n\n"
            f"{_signature(sha)}, by RobotArena360 `{commit}` for leaderboard {provenance.leaderboard()['version']}")


def scoring_assets(api, folder: Path) -> Path:
    """The few small scene files the rubric reads, from the official release."""
    official = provenance.leaderboard()
    api.snapshot_download(official["assets_repo"], repo_type="dataset", revision=official["assets_revision"],
                          allow_patterns=SCORING_FILES, local_dir=folder)
    return folder


def review_all(api, repo: str, work: Path, *, only: int | None = None, dry_run: bool = False, log=print) -> int:
    """Check every open pull request that needs it; returns how many checks did not finish."""
    bot = api.whoami()["name"]
    heads, verdicts, unfinished = {}, {}, 0
    numbers = sorted(d.num for d in api.get_repo_discussions(
        repo, repo_type="dataset", discussion_type="pull_request", discussion_status="open"))
    if only is not None and only not in numbers:
        raise SystemExit(f"{repo} has no open pull request #{only}")
    for number in numbers:
        heads[number] = api.dataset_info(repo, revision=f"refs/pr/{number}").sha
        details = api.get_discussion_details(repo, number, repo_type="dataset")
        verdicts[number] = earlier_verdict(details, heads[number], bot)
    todo = [only] if only is not None else [n for n in numbers if verdicts[n] is None]
    log(f"{len(numbers)} open pull request(s), to check: {todo or 'none'}")
    if not todo:
        return 0

    # What a new submission may not copy: accepted packages and open ones that passed.
    accepted, assets = work / "accepted", scoring_assets(api, work / "assets")
    accepted.mkdir()
    api.snapshot_download(repo, repo_type="dataset", revision="main", local_dir=accepted / "main",
                          allow_patterns=f"submissions/*/{submission.SUBMISSION_JSON}")

    def remember(number: int, folder: str) -> None:
        api.hf_hub_download(repo, f"{folder}/{submission.SUBMISSION_JSON}", repo_type="dataset",
                            revision=heads[number], local_dir=accepted / f"pr-{number}")

    for number in numbers:
        if verdicts[number] == PASSED and number not in todo:
            remember(number, submitted_folder(api, repo, heads[number]))

    for number in todo:
        sha = heads[number]
        with tempfile.TemporaryDirectory(dir=work) as download:
            try:
                folder = submitted_folder(api, repo, sha)
                api.snapshot_download(repo, repo_type="dataset", revision=sha, local_dir=download,
                                      allow_patterns=f"{folder}/*")
                verdict, output = run_check(Path(download) / folder, assets, accepted)
                if verdict == PASSED:
                    remember(number, folder)
            except Rejected as exc:
                verdict, output = FAILED, f"  ERROR  {exc}"
            except Exception as exc:  # noqa: BLE001 - e.g. the Hub is down: the next run tries again
                log(f"#{number} {sha[:12]}: not checked, will be tried again ({type(exc).__name__}: {str(exc)[:300]!r})")
                unfinished += 1
                continue
        unfinished += verdict == CRASHED
        log(f"#{number} {sha[:12]}: {verdict}")
        text = comment_text(verdict, output, sha)
        if dry_run:
            log(text)
        else:
            api.comment_discussion(repo, number, comment=text, repo_type="dataset")
    return unfinished


def main(argv: list[str] | None = None) -> int:
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(prog="python -m robotarena360.submission_bot", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=os.environ.get(submission.REPO_ENV, submission.DEFAULT_REPO))
    parser.add_argument("--pr", type=int, default=None, help="Check this pull request, even if it was checked before.")
    parser.add_argument("--dry-run", action="store_true", help="Print the comments instead of posting them.")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="ra360-review-") as work:
        unfinished = review_all(HfApi(), args.repo, Path(work), only=args.pr, dry_run=args.dry_run)
    return 1 if unfinished else 0


if __name__ == "__main__":
    sys.exit(main())
