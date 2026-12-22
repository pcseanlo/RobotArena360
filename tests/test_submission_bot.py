"""The review bot against a fake Hub: what it checks, what it posts, and whom it believes."""

from __future__ import annotations

import json
import shutil
import subprocess
import types
from fnmatch import fnmatch
from pathlib import Path

import pytest

from robotarena360 import submission_bot as bot

MAIN = {".gitattributes": "x", "submissions/old/submission.json": '{"trajectories": {}}'}


class FakeHub:
    """A dataset whose revisions are {path: text} dicts; each commit is named after its content's owner."""

    def __init__(self):
        self.files = {"main0": dict(MAIN)}
        self.prs: dict[int, dict] = {}
        self.posted: list[tuple[int, str]] = []

    def push(self, number, sha, added, base=MAIN):
        self.files[sha] = {**base, **added}
        pr = self.prs.setdefault(number, {"events": []})
        pr["sha"] = sha

    def say(self, number, author, text):
        self.prs[number]["events"].append(types.SimpleNamespace(author=author, content=text))

    def whoami(self):
        return {"name": "ra360-bot"}

    def get_repo_discussions(self, repo, **kwargs):
        assert kwargs == {"repo_type": "dataset", "discussion_type": "pull_request", "discussion_status": "open"}
        return [types.SimpleNamespace(num=n) for n in sorted(self.prs, reverse=True)]

    def dataset_info(self, repo, revision):
        return types.SimpleNamespace(sha=self.prs[int(revision.rsplit("/", 1)[1])]["sha"])

    def get_discussion_details(self, repo, number, repo_type):
        return types.SimpleNamespace(events=self.prs[number]["events"])

    def list_repo_commits(self, repo, repo_type, revision="main0"):
        return [types.SimpleNamespace(commit_id=c) for c in dict.fromkeys([revision, "main0"])]

    def list_repo_tree(self, repo, revision, recursive, repo_type):
        yield types.SimpleNamespace(path="submissions")  # a folder
        for path, text in self.files[revision].items():
            yield types.SimpleNamespace(path=path, blob_id=text, size=len(text))

    def _write(self, revision, path, local_dir):
        target = Path(local_dir) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.files[revision][path])

    def snapshot_download(self, repo, repo_type, revision, allow_patterns, local_dir):
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        revision = "main0" if revision == "main" else revision
        for path in self.files.get(revision, {}):
            if isinstance(allow_patterns, str) and fnmatch(path, allow_patterns):
                self._write(revision, path, local_dir)

    def hf_hub_download(self, repo, path, repo_type, revision, local_dir):
        self._write(revision, path, local_dir)

    def comment_discussion(self, repo, number, comment, repo_type):
        self.posted.append((number, comment))
        self.say(number, "ra360-bot", comment)


def _package(name, trajectory="t"):
    return {f"submissions/{name}/submission.json": json.dumps({"trajectories": {"a.npz": trajectory}})}


@pytest.fixture
def hub():
    return FakeHub()


@pytest.fixture
def checks(monkeypatch):
    """Replaces the checker: records what it was given; passes unless the trajectory was seen before."""
    calls = []

    def run_check(package, assets, accepted):
        mine = json.loads((package / "submission.json").read_text())["trajectories"]
        known = {p.parent.name: json.loads(p.read_text())["trajectories"] for p in accepted.rglob("submission.json")}
        calls.append((package.name, sorted(known)))
        copied = any(mine == theirs for theirs in known.values())
        return (bot.FAILED, "  ERROR  copied") if copied else (bot.PASSED, "[submit] 0 error(s), 0 note(s)")

    monkeypatch.setattr(bot, "run_check", run_check)
    return calls


def _review(hub, tmp_path, **kwargs):
    work = tmp_path / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    return bot.review_all(hub, "org/data", work, log=lambda *_: None, **kwargs)


def test_each_commit_is_checked_once(hub, checks, tmp_path):
    hub.push(1, "sha1", _package("lab-vla"))
    assert _review(hub, tmp_path) == 0 and _review(hub, tmp_path) == 0
    assert checks == [("lab-vla", ["old"])]
    ((number, text),) = hub.posted
    assert number == 1 and text.startswith("**Automatic check: passed**") and "`sha1`" in text

    hub.push(1, "sha2", _package("lab-vla", "fixed"))
    _review(hub, tmp_path)
    assert len(hub.posted) == 2 and "`sha2`" in hub.posted[1][1]
    _review(hub, tmp_path, only=1)  # a maintainer asks again
    assert len(hub.posted) == 3


def test_a_dry_run_posts_nothing(hub, checks, tmp_path):
    hub.push(1, "sha1", _package("lab-vla"))
    _review(hub, tmp_path, dry_run=True)
    assert len(checks) == 1 and hub.posted == []


def test_somebody_elses_verdict_is_ignored(hub, checks, tmp_path):
    hub.push(1, "sha1", _package("lab-vla"))
    hub.say(1, "submitter", bot.comment_text(bot.PASSED, "", "sha1"))
    _review(hub, tmp_path)
    assert len(checks) == 1 and len(hub.posted) == 1


def test_copies_of_open_submissions_are_found(hub, checks, tmp_path):
    hub.push(1, "sha1", _package("lab-vla"))
    _review(hub, tmp_path)
    hub.push(2, "sha2", _package("copycat"))   # the same trajectories, in a later run of the bot
    hub.push(3, "sha3", _package("other", "u"))
    hub.push(4, "sha4", _package("copycat2", "u"))  # and within the same run
    _review(hub, tmp_path)
    verdicts = {n: bot.earlier_verdict(types.SimpleNamespace(events=hub.prs[n]["events"]), hub.prs[n]["sha"],
                                       "ra360-bot") for n in hub.prs}
    assert verdicts == {1: bot.PASSED, 2: bot.FAILED, 3: bot.PASSED, 4: bot.FAILED}
    assert checks[1] == ("copycat", ["lab-vla", "old"])  # failed submissions are not compared with


@pytest.mark.parametrize("files, expected", [
    ({**MAIN, **_package("x"), ".gitattributes": "changed"}, "may not change or delete existing files: .gitattributes"),
    ({k: v for k, v in MAIN.items() if k == ".gitattributes"} | _package("x"), "delete existing files: submissions/old"),
    ({**MAIN, **_package("x"), **_package("y")}, "exactly one folder"),
    ({**MAIN, **_package("x"), "README.md": "hi"}, "exactly one folder"),
    ({**MAIN, "submissions/loose.json": "{}"}, "exactly one folder"),
    ({**MAIN, "submissions/old/more.csv": "1"}, "submissions/old already exists"),
    ({**MAIN, **_package("x"), "submissions/x/notes.csv": "1" * 6_000_000}, "unexpectedly large"),
])
def test_other_changes_are_refused_without_a_download(hub, checks, tmp_path, files, expected):
    hub.push(1, "sha1", files, base={})
    assert _review(hub, tmp_path) == 0
    assert checks == [] and expected in hub.posted[0][1] and "needs changes" in hub.posted[0][1]


def test_one_unreachable_submission_does_not_stop_the_others(hub, checks, tmp_path, monkeypatch):
    hub.push(1, "sha1", _package("one"))
    hub.push(2, "sha2", _package("two", "u"))
    real = hub.list_repo_tree

    def flaky(repo, revision, **kwargs):
        if revision == "sha1":
            raise ConnectionError("down")
        return real(repo, revision=revision, **kwargs)

    monkeypatch.setattr(hub, "list_repo_tree", flaky)
    assert _review(hub, tmp_path) == 1  # the job fails, so a maintainer hears of it
    assert [number for number, _ in hub.posted] == [2]


@pytest.mark.parametrize("code, printed, verdict", [
    (0, "[submit] 0 error(s), 1 note(s)", bot.PASSED),
    (1, "  ERROR  x\n\n[submit] 1 error(s), 0 note(s)\n", bot.FAILED),
    (2, "ra360: not a submission package", bot.FAILED),
    (1, "Traceback (most recent call last):\nRecursionError", bot.CRASHED),
    (1, "", bot.CRASHED),
    (-9, "", bot.CRASHED),
])
def test_verdict_from_the_checker(monkeypatch, tmp_path, code, printed, verdict):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    seen = {}

    def run(command, **kwargs):
        seen.update(kwargs["env"])
        return types.SimpleNamespace(returncode=code, stdout="[submit] re-scored 20/120 episodes\n" + printed)

    monkeypatch.setattr(subprocess, "run", run)
    got, output = bot.run_check(tmp_path, tmp_path, tmp_path)
    assert got == verdict and "re-scored" not in output
    assert "HF_TOKEN" not in seen and "PATH" in seen


def test_submitted_text_stays_inside_the_code_block():
    text = bot.comment_text(bot.FAILED, "ERROR ```\n@everyone [x](http://evil) /home/runner/work/x.npz\n" + "y" * 50000, "sha1")
    assert text.count("```") == 2 and "/home/runner" not in text and len(text) < 14000
