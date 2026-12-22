"""``ra360 submit``: what blocks a submission, what is disclosed, and what leaves the machine.

Runs are synthetic (two scenes, two episodes each) and the rubric is replaced by a rule on the
recorded object height, so no assets, simulator or network are needed.
"""

from __future__ import annotations

import json
import types

import numpy as np
import pytest

from robotarena360 import cli
from robotarena360 import config as ra_config
from robotarena360 import paths as ra_paths
from robotarena360 import provenance
from robotarena360 import submission
from robotarena360.scoring.loader import Episode

SCENES = ["droid2", "droid7"]
OFFICIAL = provenance.leaderboard()
SECRET = "/home/some user/private lab"
STEPS = 1200


@pytest.fixture(autouse=True)
def fake_rubric(monkeypatch):
    def score(episode, assets_root=None):
        lifted = bool(episode._d["object_pos"][-1, 0, 2] > 0.1)
        return {"scene": episode.id.scene, "success": lifted, "score": float(lifted), "peak_score": float(lifted),
                "final_score": float(lifted), "cleanliness": 1.0, "success_step": None, "stage_peaks": {"lift": 1.0}}

    monkeypatch.setattr(submission, "score_episode", score)
    monkeypatch.setattr(provenance, "in_history", lambda commit: commit == "a" * 40)
    monkeypatch.setattr(submission, "load_task", lambda scene: types.SimpleNamespace(instruction=f"do {scene}"))
    monkeypatch.setattr(submission, "result_record", lambda result, instruction: {**result, "instruction": instruction})


@pytest.fixture(autouse=True)
def assets(tmp_path, monkeypatch) -> str:
    root = tmp_path / "assets"
    root.mkdir()
    monkeypatch.setenv("ROBOTARENA360_ASSETS", str(root))
    monkeypatch.setenv("RA360_LOCAL_CONFIG", str(tmp_path / "none.yaml"))
    return str(root)


def _arrays(seed: int, success: bool) -> dict:
    rng = np.random.default_rng(seed)
    objects = np.zeros((STEPS, 1, 3), np.float32)
    objects[-1, 0, 2] = 0.2 if success else 0.0
    arm = np.cumsum(rng.normal(size=(STEPS, 7)), axis=0).astype(np.float32)
    physics = {"arm_gain_profile": "stock", "arm_action_delay_steps": 2, "noslip_iterations": 5,
               "object_materials": {"obj": {"asset_file": f"{SECRET}/bowl.glb"}}}
    return {
        "step": np.arange(STEPS, dtype=np.int32), "env_dt": np.full(STEPS, 0.02, np.float32),
        "policy_action_new": np.ones(STEPS, bool), "arm_joint_qpos": arm - arm[0],
        "gripper_qpos": np.zeros((STEPS, 2), np.float32), "ee_pos": np.zeros((STEPS, 3), np.float32),
        "object_pos": objects, "object_quat_wxyz": np.zeros((STEPS, 1, 4), np.float32),
        "collision_profile_json": np.asarray(json.dumps(physics)),
    }


class Run:
    """A finished two-scene run folder, as ``ra360 run`` leaves it."""

    def __init__(self, root):
        self.dir = root / "results" / "full" / "gr00t"
        self.dir.mkdir(parents=True)
        self.npz = []
        for i, scene in enumerate(SCENES):
            for j in range(2):
                self.npz.append(self.add(scene, minute=10 * i + j + 1, seed=10 * i + j, success=j == 0))
        cfg = ra_config.load_config("gr00t", overrides=[
            "run.episodes=2", "policy.host=secret-node-7", f"run.output_root={root}/results"])
        self.manifest = {
            "format": 1, "started": "2026-12-20T10:00:00",
            "versions": {"robotarena360": {"commit": "a" * 40, "changed_files": []},
                         "eden": {"commit": OFFICIAL["eden_commit"], "changed_files": [],
                                  "changed_since_leaderboard": []},
                         "packages": dict(OFFICIAL["packages"])},
            "config": cfg,
            "scenes": {s: {"started": f"2026-12-20T10:{10 * i:02d}:00", "finished": f"2026-12-20T10:{10 * i + 9:02d}:00",
                           "exit_code": 0, "assets": OFFICIAL["scenes"][s]} for i, s in enumerate(SCENES)},
        }
        self.write_manifest()

    def add(self, scene, minute, seed, success, **changes):
        stamp = f"20261220_10{minute:02d}00"
        folder = self.dir / f"{scene}_{stamp}_gr00t"
        folder.mkdir()
        path = folder / f"{scene}_{stamp}_franka_ep00_gr00t_{'success' if success else 'fail'}_sim_stats.npz"
        np.savez_compressed(path, **{**_arrays(seed, success), **changes})
        path.with_name(path.name.replace("_sim_stats.npz", "_main.mp4")).write_bytes(b"video")
        return path

    def rewrite(self, index, **changes):
        with np.load(self.npz[index]) as npz:
            data = {k: npz[k] for k in npz.files}
        np.savez_compressed(self.npz[index], **{**data, **changes})

    def write_manifest(self):
        (self.dir / "run_manifest_20261220_100000.json").write_text(json.dumps(self.manifest))

    def check(self, assets):
        return submission.check_run(self.dir, assets, scenes=SCENES, per_scene=2, log=lambda *_: None)

    def package(self, assets, out):
        report = self.check(assets)
        assert not report.errors
        return submission.build_package(self.dir, report, {"name": "My VLA", "organization": "Lab"}, out)


@pytest.fixture
def run(tmp_path) -> Run:
    return Run(tmp_path)


def _verify(package, assets):
    return submission.verify_package(package, assets, scenes=SCENES, per_scene=2, log=lambda *_: None)


def _errors(report) -> str:
    return "\n".join(report.errors)


# ------------------------------------------------------------------ checks


def test_a_complete_run_passes(run, assets):
    report = run.check(assets)
    assert report.errors == [] and report.warnings == []
    assert report.summary["macro"]["macro_success_rate"] == 0.5
    assert report.summary["macro"]["provisional"] is False


def test_an_edited_score_file_does_not_count(run, assets):
    failed = run.npz[1]
    failed.with_name(failed.name.replace("_sim_stats.npz", "_score.json")).write_text('{"success": true, "score": 1.0}')
    report = run.check(assets)
    assert report.summary["macro"]["macro_success_rate"] == 0.5
    assert "disagrees with the trajectory" in report.warnings[0]


@pytest.mark.parametrize("override, expected", [
    ("physics.arm_gain_profile=pi-sysid", "physics.arm_gain_profile"),
    ("run.max_steps=2400", "run.max_steps"),
    ("nyx.spp=8", "nyx.spp"),
    ("policy.extra_args=[--no-weld]", "can override benchmark flags"),
])
def test_a_changed_benchmark_setting_blocks(run, assets, override, expected):
    run.manifest["config"] = ra_config.load_config("gr00t", overrides=[override])
    run.write_manifest()
    assert expected in _errors(run.check(assets))


def test_a_changed_policy_setting_is_disclosed(run, assets):
    ra_config.set_path(run.manifest["config"], "policy.pi_droid.exec_horizon", 4)
    run.write_manifest()
    report = run.check(assets)
    assert report.errors == [] and "exec_horizon = 4" in report.warnings[0]


def test_settings_recorded_by_the_simulator_are_checked_too(run, assets):
    run.rewrite(0, collision_profile_json=np.asarray(json.dumps({"arm_gain_profile": "pi-sysid"})))
    assert "recorded arm_gain_profile = 'pi-sysid'" in _errors(run.check(assets))


def test_episodes_need_a_manifest_that_covers_them(run, assets):
    run.manifest["scenes"]["droid7"]["finished"] = "2026-12-20T10:10:30"
    run.write_manifest()
    assert "2 episode(s) have no run manifest" in _errors(run.check(assets))


def test_local_code_changes_are_disclosed_and_an_unknown_commit_blocks(run, assets):
    run.manifest["versions"]["robotarena360"]["changed_files"] = ["robotarena360/evaluator.py"]
    run.manifest["versions"]["eden"]["commit"] = None
    run.write_manifest()
    report = run.check(assets)
    assert "robotarena360/evaluator.py" in report.warnings[0]
    assert "eden commit is unknown" in _errors(report)


def test_another_simulator_or_scene_release_blocks(run, assets):
    run.manifest["versions"]["packages"]["genesis-world"] = "1.5.0"
    run.manifest["versions"]["eden"]["changed_since_leaderboard"] = ["eden/envs/base.py"]
    run.manifest["scenes"]["droid7"]["assets"] = "0" * 64
    run.write_manifest()
    errors = _errors(run.check(assets))
    assert "genesis-world 1.5.0 was used, leaderboard v1 needs" in errors
    assert "the simulator differs" in errors and "eden/envs/base.py" in errors
    assert "scene files differ from the official release: droid7" in errors


def test_a_new_policy_adapter_is_allowed_and_disclosed(run, assets):
    eden = run.manifest["versions"]["eden"]
    eden.update(commit="c" * 40, changed_since_leaderboard=["eden/extensions/policies/myvla/policy.py"])
    run.manifest["versions"]["robotarena360"]["commit"] = "d" * 40
    run.write_manifest()
    report = run.check(assets)
    assert report.errors == []
    assert "policies/myvla/policy.py" in report.warnings[0] and "not in the history" in report.warnings[1]

    eden["changed_since_leaderboard"] = None  # e.g. a shallow clone of another commit
    run.write_manifest()
    assert "cannot be compared with the leaderboard's commit" in _errors(run.check(assets))


def test_the_leaderboard_file_matches_this_checkout():
    """Moving the Eden submodule or the scene list changes the benchmark: raise the leaderboard version."""
    pinned = provenance._output(["git", "-C", ra_paths.REPO_ROOT, "rev-parse", "HEAD:Eden"])
    if pinned is None:
        pytest.skip("not a git checkout")
    assert OFFICIAL["eden_commit"] == pinned
    scenes = ra_config.load_yaml(ra_config._config_file("droid_benchmark", "scenes"))["scenes"]
    assert list(OFFICIAL["scenes"]) == scenes


def test_too_few_episodes_block_and_the_loss_is_disclosed(run, assets):
    run.npz[1].unlink()
    report = run.check(assets)
    assert "droid2 (1/2)" in _errors(report)
    assert "no longer in the run folder: droid2 (1)" in report.warnings[0]


def test_only_the_first_episodes_count(run, assets):
    run.add("droid2", minute=8, seed=99, success=True)
    report = run.check(assets)
    assert report.errors == [] and report.summary["scenes"]["droid2"]["success_rate"] == 0.5
    assert "beyond the first 2 do not count: droid2 (1)" in report.warnings[0]


def test_tampered_trajectories_block(run, assets):
    moved = _arrays(0, True)["object_pos"] + np.float32([0.02, 0, 0])
    run.rewrite(0, object_pos=moved)
    with np.load(run.npz[2]) as other:
        run.rewrite(3, arm_joint_qpos=other["arm_joint_qpos"], object_pos=other["object_pos"])
    short = np.ones(STEPS, bool)
    short[600:] = False
    run.rewrite(1, policy_action_new=short)
    errors = _errors(run.check(assets))
    assert "droid2: the objects start up to 0.0200 m apart" in errors
    assert "is the same trajectory as" in errors
    assert "600 policy actions instead of 1200" in errors


class _Bomb:
    def __reduce__(self):
        return (pytest.fail, ("a pickle inside a submitted npz was executed",))


def test_pickled_objects_are_never_loaded(run, assets):
    np.savez(run.npz[0], step=np.array([_Bomb()], dtype=object))
    assert "unreadable" in _errors(run.check(assets))
    with pytest.raises(ValueError, match="allow_pickle"):
        Episode.from_npz(run.npz[0])


def test_a_file_that_would_fill_the_memory_is_not_loaded(run, assets, monkeypatch):
    monkeypatch.setattr(submission, "MAX_UNPACKED_BYTES", 1000)
    assert "unreadable (unpacks to" in _errors(run.check(assets))


# ------------------------------------------------------------------ packages


def test_package_round_trip_keeps_results_and_drops_local_paths(run, assets, tmp_path):
    package = run.package(assets, tmp_path / "package")
    report = _verify(package, assets)
    assert report.errors == [] and report.summary["macro"]["macro_success_rate"] == 0.5
    assert len(list(package.rglob("*_main.mp4"))) == 4

    text = "".join(p.read_text() for p in package.iterdir() if p.is_file())
    for path in package.rglob("*.npz"):
        with np.load(path) as npz:
            text += str(npz["collision_profile_json"])
    assert "bowl.glb" in text
    for private in ("some user", "private lab", "secret-node-7", str(tmp_path)):
        assert private not in text


@pytest.mark.parametrize("text, expected", [
    ("/home/a b/x.glb", "<local>/x.glb"),
    ("read from /home/me/x.json, then /data/y", "read from <local>/x.json, then <local>/y"),
    ("https://huggingface.co/org/model", "https://huggingface.co/org/model"),
    ("gs://bucket/checkpoints/pi05", "gs://bucket/checkpoints/pi05"),
    ("masks/result.json", "masks/result.json"),
])
def test_scrub(text, expected):
    assert submission.scrub(text) == expected


def test_verify_catches_edits(run, assets, tmp_path):
    package = run.package(assets, tmp_path / "package")
    path = package / submission.SUBMISSION_JSON
    data = json.loads(path.read_text())
    data["results"]["macro_success_rate"] = 0.9
    path.write_text(json.dumps(data))
    errors = _errors(_verify(package, assets))
    assert "checksum mismatch: submission.json" in errors and "differ from the re-scored" in errors

    path.write_text("[" * 100_000)
    with pytest.raises(submission.SubmissionError, match="not a submission package"):
        _verify(package, assets)
    path.write_text(json.dumps(data))

    next(package.rglob("*droid7*.npz")).unlink()
    errors = _errors(_verify(package, assets))
    assert "do not match SHA256SUMS" in errors and "disclosed episode counts" in errors


def test_verify_refuses_files_that_do_not_belong(run, assets, tmp_path):
    package = run.package(assets, tmp_path / "package")
    (package / "setup.py").write_text("print()")
    with open(package / submission.CHECKSUMS, "a") as listed:
        listed.write(f"{submission._sha256(package / 'setup.py')}  setup.py\n")
    assert _errors(_verify(package, assets)) == "not part of a submission package: setup.py"


def test_verify_finds_copied_trajectories(run, assets, tmp_path):
    accepted = tmp_path / "accepted"
    package = run.package(assets, accepted / "ours")
    check = dict(scenes=SCENES, per_scene=2, log=lambda *_: None, accepted=accepted)
    assert submission.verify_package(package, assets, **check).errors == []  # not a copy of itself
    earlier = accepted / "lab-earlier" / submission.SUBMISSION_JSON
    earlier.parent.mkdir()
    earlier.write_text((package / submission.SUBMISSION_JSON).read_text())
    assert _errors(submission.verify_package(package, assets, **check)) == \
        "4 trajectories are identical to ones in lab-earlier"


def test_an_unrelated_folder_is_not_overwritten(run, assets, tmp_path):
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "thesis.tex").write_text("x")
    with pytest.raises(submission.SubmissionError, match="not a submission package"):
        run.package(assets, tmp_path / "mine")
    assert (tmp_path / "mine" / "thesis.tex").exists()


# ------------------------------------------------------------------ command line


@pytest.fixture
def hub(monkeypatch):
    """Records uploads instead of sending them, and shrinks the benchmark to the synthetic run."""
    calls = []

    class FakeApi:
        role = "write"

        def whoami(self):
            return {"name": "tester", "auth": {"accessToken": {"role": self.role}}}

        def upload_folder(self, **kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(pr_url="https://hub/pr/1", pr_num=1, commit_url=None)

        def change_discussion_status(self, repo_id, discussion_num, new_status, *, repo_type):
            calls.append((repo_id, discussion_num, new_status, repo_type))

    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)
    real = submission.check_run
    monkeypatch.setattr(submission, "check_run", lambda d, a: real(d, a, scenes=SCENES, per_scene=2))
    return calls


INFO = ["--name", "My VLA", "--organization", "Lab", "--checkpoint", "closed", "--trained-on-scenes", "no"]


def test_dry_run_packages_without_uploading(run, hub, capsys):
    assert cli.main(["submit", str(run.dir), "--dry-run"]) == 0
    assert hub == [] and (run.dir.parent / "gr00t_submission" / "submission.json").is_file()
    assert "still needed to submit: --name" in capsys.readouterr().out


def test_submit_opens_a_pull_request_only_after_confirmation(run, hub, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "no")
    assert cli.main(["submit", str(run.dir), *INFO]) == 1 and hub == []
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    assert cli.main(["submit", str(run.dir), *INFO, "--repo", "org/data"]) == 0
    call, status = hub
    assert status == ("org/data", 1, "open", "dataset")  # not left as a draft
    assert call["create_pr"] is True and call["repo_id"] == "org/data" and call["repo_type"] == "dataset"
    assert call["path_in_repo"].startswith("submissions/lab-my-vla-")
    assert "https://hub/pr/1" in capsys.readouterr().out


def test_a_read_only_token_is_refused_before_packaging(run, hub, monkeypatch, capsys):
    monkeypatch.setattr("huggingface_hub.HfApi.role", "read")
    assert cli.main(["submit", str(run.dir), "--yes", *INFO]) == 2
    assert "read-only" in capsys.readouterr().err
    assert hub == [] and not (run.dir.parent / "gr00t_submission").exists()


def test_submit_refuses_a_bad_run_and_missing_details(run, hub, capsys):
    assert cli.main(["submit", str(run.dir), "--yes"]) == 2
    assert "missing --name --organization --checkpoint --trained-on-scenes" in capsys.readouterr().err
    run.npz[0].unlink()
    assert cli.main(["submit", str(run.dir), "--yes", *INFO]) == 1
    assert hub == [] and not (run.dir.parent / "gr00t_submission").exists()
