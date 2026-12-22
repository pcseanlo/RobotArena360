"""Turn a finished benchmark run into a leaderboard submission, and check one.

``check_run`` re-scores every trajectory (a ``*_score.json`` is never trusted) and checks the run
against the benchmark protocol. ``build_package`` copies what reviewers need into a folder with the
submitter's machine paths removed, ``upload`` opens a pull request with it on the submissions
dataset, and ``verify_package`` repeats every check on a package somebody else built.

What these checks cannot see: episodes left out on purpose and never disclosed, or trajectories
that did not come from the simulator. Those need a re-run of the policy. See docs/SUBMITTING.md.
"""

from __future__ import annotations

import concurrent.futures
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from robotarena360 import config as ra_config
from robotarena360 import provenance
from robotarena360.scoring import batch as ra_batch
from robotarena360.scoring import load_task, result_record, score_episode
from robotarena360.scoring.loader import Episode, find_episodes, parse_episode_path

DEFAULT_REPO = "pcseanlo/RobotArena360_Submissions"
REPO_ENV = "RA360_SUBMISSIONS_REPO"
PACKAGE_FORMAT = 1
SUBMISSION_JSON = "submission.json"
CHECKSUMS = "SHA256SUMS"
STATS_SUFFIX = "_sim_stats.npz"

ATTESTATION = (
    "One policy, with the same checkpoint and settings for every scene; no scripted or per-scene "
    "actions; no episode was removed, repeated or selected by its outcome."
)

# Config keys that may differ from the shipped benchmark: where a run lives and who serves it, how it
# was split into parts (coverage is counted from the episodes) and scoring (redone here).
FREE_KEYS = {
    "run.name", "run.output_root", "run.scenes", "run.scenes_file", "run.episodes", "run.seed",
    "assets.root", "policy.name", "policy.host", "policy.port", "policy.ready_timeout_s",
}
FREE_SECTIONS = ("scoring.", "recording.")
# extra_args reach the evaluator last and can override any benchmark flag.
ALLOWED_EXTRA_ARGS = ([], ["--robot", "franka"])
# Where a new policy's adapter goes; everything else in Eden is the simulator.
EDEN_POLICY_DIR = "eden/extensions/policies/"

TRAJECTORY_KEYS = ("step", "env_dt", "policy_action_new", "arm_joint_qpos", "gripper_qpos", "ee_pos",
                   "object_pos", "object_quat_wxyz", "collision_profile_json")
# Every reset puts the arm and the settled objects back in the same place.
START_TOLERANCE_M = 1e-3
START_TOLERANCE_RAD = 1e-3
MAX_UNPACKED_BYTES = 200e6  # a trajectory unpacks to about 10 MB; a hostile one could fill the memory

PACKAGE_FILES = re.compile(r"submission\.json|SHA256SUMS|episodes\.csv|summary\.json|leaderboard\.md|"
                           r"run_manifest_\w+\.json|[^/]+/[^/]+_(sim_stats\.npz|main\.mp4)")

_ABSOLUTE_PATH = re.compile(r"(?<![\w.:/])~?(?:/[^/\s\"',;]+)+/([^/\s\"',;]+)")


class SubmissionError(RuntimeError):
    pass


@dataclass
class Report:
    """Outcome of :func:`check_run`. ``errors`` block a submission, ``warnings`` are published with it."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    episodes: list[Path] = field(default_factory=list)       # the episodes that count
    rows: list[dict] = field(default_factory=list)           # their re-scored results
    summary: dict = field(default_factory=dict)
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    manifests: list[tuple[str, dict]] = field(default_factory=list)
    trajectories: dict[str, str] = field(default_factory=dict)   # npz path in the run -> digest


# --------------------------------------------------------------------------- config


def _flatten(cfg: Mapping, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in cfg.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(_flatten(value, f"{dotted}."))
        else:
            out[dotted] = value
    return out


def _is_free(key: str) -> bool:
    return key in FREE_KEYS or key.startswith(FREE_SECTIONS)


def _differences(got: Mapping, want: Mapping) -> dict[str, tuple[Any, Any]]:
    """Leaves that differ, a missing leaf counting as None (which emits no evaluator flag)."""
    a, b = _flatten(got), _flatten(want)
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if not _is_free(k) and a.get(k) != b.get(k)}


def benchmark_config(policy: str) -> tuple[dict, dict]:
    """(benchmark settings, the same with the shipped policy file on top); no machine-local layer."""
    base = ra_config.load_yaml(os.path.join(ra_config.CONFIGS_DIR, ra_config.DEFAULT_CONFIG))
    visual = ra_config.get_path(base, "render.visual_profile")
    base = ra_config.deep_merge(base, ra_config.load_yaml(
        os.path.join(ra_config.CONFIGS_DIR, "visual", f"{visual}.yaml")))
    # The policy name comes from the submission: look it up, never treat it as a path.
    shipped = {p.stem: p for p in Path(ra_config.CONFIGS_DIR, "policies").glob("*.yaml")}
    if policy not in shipped:
        return base, base
    return base, ra_config.deep_merge(base, ra_config.load_yaml(str(shipped[policy])))


def _check_config(cfg: Mapping, report: Report) -> None:
    policy = str(ra_config.get_path(cfg, "policy.name"))
    base, expected = benchmark_config(policy)
    for key, (got, want) in _differences(cfg, expected).items():
        if key in ("policy.extra_args", "extra_args"):
            continue
        if key.startswith("policy."):
            report.warnings.append(f"policy setting {key} = {got!r} (shipped config: {want!r})")
        else:
            report.errors.append(f"benchmark setting changed: {key} = {got!r}, the benchmark uses {want!r}")
    for key in ("policy.extra_args", "extra_args"):
        extra = [token for arg in ra_config.get_path(cfg, key) or [] for token in str(arg).split()]
        if extra not in ALLOWED_EXTRA_ARGS:
            report.errors.append(f"{key} = {extra} can override benchmark flags; use policy.<name> keys instead")
    for key, (got, want) in _differences(expected, base).items():
        if not key.startswith("policy."):
            report.warnings.append(f"the {policy} config sets {key} = {got!r} (other policies: {want!r})")


# --------------------------------------------------------------------------- run manifests


def _load_manifests(run_dir: Path, report: Report) -> None:
    for path in sorted(run_dir.glob(provenance.MANIFEST_GLOB)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            data["config"]["policy"]["name"], data["versions"]["packages"], data["scenes"].items()  # noqa: B018
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            report.errors.append(f"{path.name}: unreadable run manifest ({exc!r})")
            continue
        report.manifests.append((path.name, data))


def _covers(manifest: Mapping, scene: str, stamp: _dt.datetime) -> bool:
    """Did this ``ra360 run`` have ``scene``'s evaluator running at ``stamp``?"""
    entry = manifest["scenes"].get(scene)
    if not entry or not entry.get("started") or stamp < _dt.datetime.fromisoformat(entry["started"]):
        return False
    return not entry.get("finished") or stamp <= _dt.datetime.fromisoformat(entry["finished"])


def _check_manifests(report: Report) -> None:
    """Tie every counted episode to the run that made it, and the runs to one policy and simulator."""
    used: dict[str, dict] = {}
    orphans = []
    for path in report.episodes:
        ident = parse_episode_path(path)
        stamp = _dt.datetime.strptime(ident.run, "%Y%m%d_%H%M%S")
        match = next(((n, m) for n, m in report.manifests if _covers(m, ident.scene, stamp)), None)
        if match is None:
            orphans.append(path.name)
        else:
            used[match[0]] = match[1]
    if orphans:
        report.errors.append(
            f"{len(orphans)} episode(s) have no run manifest, so the simulator version is unknown "
            f"(recorded before `ra360 run` wrote manifests, or copied in): {_some(orphans)}")
    if not used:
        return

    manifests = list(used.values())
    first = manifests[0]
    for other in manifests[1:]:
        changed = [k for k in _differences(other["config"], first["config"])]
        if ra_config.get_path(other["config"], "policy.name") != ra_config.get_path(first["config"], "policy.name"):
            changed.append("policy.name")
        if changed:
            report.errors.append(f"parts of the run used different settings: {_some(changed)}")
        for name in ("robotarena360", "eden", "packages"):
            if other["versions"].get(name) != first["versions"].get(name):
                report.errors.append(f"parts of the run used different {name} versions")
    _check_config(first["config"], report)

    _check_versions(first["versions"], report)

    official = provenance.leaderboard()["scenes"]
    counted = {parse_episode_path(path).scene for path in report.episodes}
    modified = sorted({scene for manifest in manifests for scene, entry in manifest["scenes"].items()
                       if scene in counted and entry.get("started") and entry.get("assets") != official.get(scene)})
    if modified:
        report.errors.append(f"scene files differ from the official release: {_some(modified, 20)} "
                             "(scripts/download_assets.sh fetches it)")


def _check_versions(versions: Mapping, report: Report) -> None:
    """The simulator must be the leaderboard's; policy code may differ, and is disclosed."""
    official = provenance.leaderboard()
    for name, want in official["packages"].items():
        if versions["packages"].get(name) != want:
            report.errors.append(f"{name} {versions['packages'].get(name)} was used, leaderboard "
                                 f"{official['version']} needs {want}")

    eden = versions.get("eden") or {}
    if not eden.get("commit"):
        report.errors.append("the eden commit is unknown: run from a git checkout")
    elif eden.get("changed_since_leaderboard") is None:
        report.errors.append(f"eden {eden['commit']} cannot be compared with the leaderboard's commit "
                             f"{official['eden_commit']}, which that checkout does not contain")
    else:
        changed = eden["changed_since_leaderboard"]
        simulator = [name for name in changed if not name.startswith(EDEN_POLICY_DIR)]
        if simulator:
            report.errors.append(f"the simulator differs from eden {official['eden_commit'][:12]} in: "
                                 f"{_some(simulator, 10)}")
        elif changed:
            report.warnings.append(f"eden policy code differs from the leaderboard's in: {_some(changed, 10)}")

    ours = versions.get("robotarena360") or {}
    if not ours.get("commit"):
        report.errors.append("the robotarena360 commit is unknown: run from a git checkout")
        return
    if not provenance.in_history(str(ours["commit"])):
        report.warnings.append(f"robotarena360 commit {ours['commit']} is not in the history of this checkout, "
                               "so its committed changes are not listed")
    if ours.get("changed_files"):
        report.warnings.append(f"robotarena360 had local changes in: {_some(ours['changed_files'], 10)}")


# --------------------------------------------------------------------------- trajectories


def _some(items: list, limit: int = 5) -> str:
    text = ", ".join(str(i) for i in items[:limit])
    return text + (f" and {len(items) - limit} more" if len(items) > limit else "")


def _physics_block(data: Mapping) -> dict:
    block = json.loads(str(data["collision_profile_json"]))
    return {k: v for k, v in block.items() if k not in ("object_materials", "objects")}


def _trajectory_problems(data: Mapping, benchmark: Mapping) -> list[str]:
    problems = []
    for key in TRAJECTORY_KEYS:
        if key in data and data[key].dtype.kind == "f" and not np.isfinite(data[key]).all():
            problems.append(f"{key} has non-finite values")
    actions, expected = int(data["policy_action_new"].sum()), int(benchmark["run"]["max_steps"])
    if actions != expected:
        problems.append(f"{actions} policy actions instead of {expected}")
    if not (np.diff(data["step"]) == 1).all():
        problems.append("control steps are missing or repeated")
    if np.ptp(data["env_dt"]) > 1e-6:
        problems.append("the control period changes during the episode")
    recorded = _physics_block(data)
    for key, want in benchmark["physics"].items():
        if key in recorded and not isinstance(want, Mapping) and recorded[key] != want:
            problems.append(f"the simulator recorded {key} = {recorded[key]!r}, the benchmark uses {want!r}")
    return problems


def _check_episode(path: Path, run_dir: Path, setup: str, assets_root: str, benchmark: Mapping,
                   report: Report) -> dict | None:
    """Re-score one episode into ``report.rows``; returns what the cross-episode checks need."""
    ident, name = parse_episode_path(path), path.name
    try:
        with zipfile.ZipFile(path) as archive:
            unpacked = sum(member.file_size for member in archive.infolist())
        if unpacked > MAX_UNPACKED_BYTES:
            raise ValueError(f"unpacks to {unpacked / 1e6:.0f} MB")
        with np.load(path, allow_pickle=False) as npz:
            data = {k: npz[k] for k in npz.files}
    except Exception as exc:  # noqa: BLE001 - a damaged or hostile file is a finding, not a crash
        report.errors.append(f"{name}: unreadable ({exc})")
        return None
    missing = [key for key in TRAJECTORY_KEYS if key not in data]
    if missing:
        report.errors.append(f"{name}: missing {', '.join(missing)}")
        return None
    try:
        report.errors += [f"{name}: {problem}" for problem in _trajectory_problems(data, benchmark)]
        result = score_episode(Episode(path, data, ident), assets_root=assets_root)
        task = load_task(ident.scene)
        record = result_record(result, instruction=ra_batch._instruction(task))
        row = ra_batch._row_from_record(record, ident, setup, str(path.relative_to(run_dir)))
        start = {"objects": data["object_pos"][0], "arm": data["arm_joint_qpos"][0], "physics": _physics_block(data)}
        digest = hashlib.sha256(data["arm_joint_qpos"].tobytes() + data["object_pos"].tobytes()).hexdigest()
    except Exception as exc:  # noqa: BLE001
        report.errors.append(f"{name}: could not be scored ({exc!r})")
        return None

    sidecar = path.with_name(name.replace(STATS_SUFFIX, "_score.json"))
    if sidecar.is_file():
        try:
            claimed = json.loads(sidecar.read_text(encoding="utf-8"))
            same = (int(bool(claimed["success"])) == row["success"]
                    and abs(float(claimed["score"]) - row["score"]) < 1e-3)
        except (ValueError, KeyError, TypeError):
            same = False
        if not same:
            report.warnings.append(f"{name}: its _score.json disagrees with the trajectory; the re-scored value counts")
    report.rows.append(row)
    report.trajectories[row["npz"]] = digest
    return {"scene": ident.scene, "name": name, "digest": digest, **start}


def _check_across(facts: list[dict], report: Report) -> None:
    seen: dict[str, str] = {}
    for fact in facts:
        if fact["digest"] in seen:
            report.errors.append(f"{fact['name']} is the same trajectory as {seen[fact['digest']]}")
        seen.setdefault(fact["digest"], fact["name"])
    if any(fact["physics"] != facts[0]["physics"] for fact in facts):
        report.errors.append("the simulator recorded different physics settings across episodes")
    by_scene: dict[str, list[dict]] = {}
    for fact in facts:
        by_scene.setdefault(fact["scene"], []).append(fact)
    for scene, group in by_scene.items():
        if len({fact["objects"].shape for fact in group}) > 1:
            report.errors.append(f"{scene}: episodes have different numbers of objects")
            continue
        for key, tolerance, unit in (("objects", START_TOLERANCE_M, "m"), ("arm", START_TOLERANCE_RAD, "rad")):
            spread = float(np.ptp(np.stack([fact[key] for fact in group]), axis=0).max())
            if spread > tolerance:
                report.errors.append(f"{scene}: the {key} start up to {spread:.4f} {unit} apart between episodes")


# --------------------------------------------------------------------------- the check


def check_run(
    run_dir: str | os.PathLike,
    assets_root: str,
    *,
    scenes: list[str] | None = None,
    per_scene: int | None = None,
    counts: dict | None = None,
    log=print,
) -> Report:
    """Re-score a run folder and check it against the benchmark.

    ``scenes`` / ``per_scene`` default to the shipped benchmark. The first ``per_scene`` episodes of
    each scene, in recording order, are the ones that count. ``counts`` are the episode counts a
    package discloses; without them they are taken from the folder and its manifests.
    """
    run_dir, report = Path(run_dir), Report()
    benchmark, _ = benchmark_config("")
    if scenes is None:
        scenes = list(ra_config.load_yaml(
            os.path.join(ra_config.CONFIGS_DIR, benchmark["run"]["scenes_file"]))["scenes"])
    per_scene = per_scene or int(benchmark["run"]["episodes"])
    _load_manifests(run_dir, report)

    found: dict[str, list[Path]] = {}
    for path in find_episodes(root=run_dir):
        try:
            found.setdefault(parse_episode_path(path).scene, []).append(path)
        except ValueError as exc:
            report.errors.append(str(exc))
    for scene in scenes:
        paths = sorted(found.get(scene, []), key=lambda p: (parse_episode_path(p).run, parse_episode_path(p).episode))
        report.episodes += paths[:per_scene]
        recorded = sum(int(ra_config.get_path(m["config"], "run.episodes") or 0)
                       for _, m in report.manifests if (m["scenes"].get(scene) or {}).get("exit_code") == 0)
        report.counts[scene] = {"recorded": max(recorded, len(paths)), "present": len(paths),
                                "submitted": len(paths[:per_scene])}
    if counts is not None:
        wrong = [s for s in scenes if (counts.get(s) or {}).get("submitted") != len(found.get(s, []))]
        if wrong:
            report.errors.append(f"the disclosed episode counts do not match the package: {_some(wrong, 20)}")
        report.counts = counts

    short = [f"{s} ({len(found.get(s, []))}/{per_scene})" for s in scenes if len(found.get(s, [])) < per_scene]
    if short:
        report.errors.append(f"{len(short)} of {len(scenes)} scenes have too few episodes: {_some(short, 20)}")
    gone = [f"{s} ({c['recorded'] - c['present']})" for s, c in report.counts.items() if c["recorded"] > c["present"]]
    if gone:
        report.warnings.append(f"episodes were recorded but are no longer in the run folder: {_some(gone, 20)}")
    extra = [f"{s} ({c['present'] - c['submitted']})" for s, c in report.counts.items() if c["present"] > c["submitted"]]
    if extra:
        report.warnings.append(f"later episodes beyond the first {per_scene} do not count: {_some(extra, 20)}")

    setup = f"{run_dir.name}/{run_dir.parent.name}"
    facts = []
    for index, path in enumerate(report.episodes, 1):
        fact = _check_episode(path, run_dir, setup, assets_root, benchmark, report)
        if fact:
            facts.append(fact)
        if index % 20 == 0 or index == len(report.episodes):
            log(f"[submit] re-scored {index}/{len(report.episodes)} episodes")
    if facts:
        _check_across(facts, report)
    if report.episodes:
        _check_manifests(report)
    report.summary = ra_batch.summarize(report.rows, benchmark_scenes=scenes, min_episodes=per_scene)
    return report


# --------------------------------------------------------------------------- the package


def scrub(value: Any) -> Any:
    """Replace absolute paths, which name the submitter's machine and account, by their last part."""
    if isinstance(value, str):
        if value.startswith(("/", "~/")):  # a path as a whole, which may contain spaces
            return f"<local>/{os.path.basename(value.rstrip('/'))}"
        return _ABSOLUTE_PATH.sub(r"<local>/\1", value)
    if isinstance(value, Mapping):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(v) for v in value]
    return value


def _scrub_text_array(array: np.ndarray) -> np.ndarray:
    def clean(text: str) -> str:
        try:
            parsed = json.loads(text)
        except ValueError:
            return scrub(text)
        return json.dumps(scrub(parsed)) if isinstance(parsed, (dict, list)) else scrub(text)

    if not any("/" in str(text) for text in np.unique(array)):
        return array
    return np.array([clean(str(text)) for text in array.ravel()]).reshape(array.shape)


def _copy_episode(path: Path, target: Path, videos: bool) -> bool:
    """Write one episode into the package; returns whether its main-camera video was included."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with np.load(path, allow_pickle=False) as npz:
        data = {k: npz[k] for k in npz.files}
    data = {k: _scrub_text_array(v) if v.dtype.kind == "U" else v for k, v in data.items()}
    np.savez_compressed(target, **data)
    video = path.with_name(path.name.replace(STATS_SUFFIX, "_main.mp4"))
    if not videos or not video.is_file():
        return False
    copy = target.with_name(video.name)
    try:
        os.link(video, copy)
    except OSError:  # another filesystem
        shutil.copyfile(video, copy)
    return True


def _sha256(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _package_files(package: Path) -> list[str]:
    return sorted(str(p.relative_to(package)) for p in package.rglob("*") if not p.is_dir() and p.name != CHECKSUMS)


def _results(report: Report) -> dict:
    keys = ("macro_success_rate", "macro_success_ci95", "macro_mean_score", "macro_score_ci95",
            "solved_scenes", "n_episodes", "n_scenes")
    return {key: report.summary["macro"][key] for key in keys}


def build_package(run_dir: str | os.PathLike, report: Report, policy: Mapping, out_dir: str | os.PathLike,
                  *, videos: bool = True) -> Path:
    """Write the submission folder: re-scored results, run manifests, trajectories and videos."""
    run_dir, package = Path(run_dir), Path(out_dir)
    if package.exists():
        if any(package.iterdir()) and not (package / SUBMISSION_JSON).is_file():
            raise SubmissionError(f"{package} exists and is not a submission package; pass another --out")
        shutil.rmtree(package)
    package.mkdir(parents=True)

    with concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        with_video = list(pool.map(
            lambda path: _copy_episode(path, package / path.relative_to(run_dir), videos), report.episodes))
    warnings = list(report.warnings)
    if not all(with_video):
        warnings.append(f"{with_video.count(False)} episode(s) without a main-camera video")

    for name, manifest in report.manifests:
        manifest = json.loads(json.dumps(manifest))
        for key in ("host", "port"):
            manifest["config"].get("policy", {}).pop(key, None)
        manifest["config"].get("run", {}).pop("output_root", None)
        (package / name).write_text(json.dumps(scrub(manifest), indent=2), encoding="utf-8")
    ra_batch.write_outputs(package, report.rows, report.summary)
    submission = {
        "format": PACKAGE_FORMAT,
        "leaderboard": provenance.leaderboard()["version"],
        "created": provenance.now(),
        "policy": dict(policy),
        "results": _results(report),
        "episodes": report.counts,
        "trajectories": report.trajectories,
        "warnings": scrub(warnings),
        "attestation": ATTESTATION,
    }
    (package / SUBMISSION_JSON).write_text(json.dumps(submission, indent=2, ensure_ascii=False), encoding="utf-8")

    names = _package_files(package)
    with concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        digests = pool.map(lambda name: _sha256(package / name), names)
    (package / CHECKSUMS).write_text("".join(f"{d}  {n}\n" for d, n in zip(digests, names)), encoding="utf-8")
    return package


def _check_copied(package: Path, report: Report, accepted: Path) -> None:
    """Compare the trajectories with those listed by the packages under ``accepted``."""
    if not accepted.is_dir():
        raise SubmissionError(f"not a folder of accepted packages: {accepted}")
    ours = set(report.trajectories.values())
    for path in sorted(accepted.rglob(SUBMISSION_JSON)):
        if path.parent.resolve() == package.resolve():
            continue
        shared = ours & set(json.loads(path.read_text(encoding="utf-8")).get("trajectories", {}).values())
        if shared:
            report.errors.append(f"{len(shared)} trajectories are identical to ones in {path.parent.name}")


def verify_package(package: str | os.PathLike, assets_root: str, *, accepted: str | os.PathLike | None = None,
                   **check_args) -> Report:
    """Every check of :func:`check_run` on a package, plus its checksums and the results it claims.

    ``accepted`` is a folder with earlier packages (their ``submission.json`` is enough) to look for
    copied trajectories in.
    """
    package = Path(package)
    links = [p.name for p in package.rglob("*") if p.is_symlink()]
    if links:
        raise SubmissionError(f"the package contains symbolic links: {_some(links)}")
    try:
        submission = json.loads((package / SUBMISSION_JSON).read_text(encoding="utf-8"))
        claimed, counts, trajectories = submission["results"], submission["episodes"], submission["trajectories"]
        made_for = submission["leaderboard"]
        listed = dict(reversed(line.split("  ", 1))
                      for line in (package / CHECKSUMS).read_text(encoding="utf-8").splitlines())
        counts = {str(s): {k: int(c[k]) for k in ("recorded", "present", "submitted")} for s, c in counts.items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise SubmissionError(f"not a submission package: {package} ({exc!r})") from exc

    report = check_run(package, assets_root, counts=counts, **check_args)
    present = _package_files(package)
    if set(present) != set(listed):
        report.errors.append(f"files do not match {CHECKSUMS}: {_some(sorted(set(present) ^ set(listed)))}")
    unexpected = [name for name in present if not PACKAGE_FILES.fullmatch(name)]
    if unexpected:
        report.errors.append(f"not part of a submission package: {_some(unexpected)}")
    damaged = [name for name in present if name in listed and _sha256(package / name) != listed[name]]
    if damaged:
        report.errors.append(f"checksum mismatch: {_some(damaged)}")
    if claimed != _results(report):
        report.errors.append(f"claimed results {claimed} differ from the re-scored {_results(report)}")
    if trajectories != report.trajectories:
        report.errors.append(f"the trajectory list in {SUBMISSION_JSON} does not match the trajectories")
    current = provenance.leaderboard()["version"]
    if made_for != current:
        report.errors.append(f"made for leaderboard {made_for}, this checkout has {current}")
    if accepted is not None:
        _check_copied(package, report, Path(accepted))
    return report


# --------------------------------------------------------------------------- upload


def package_size(package: str | os.PathLike) -> int:
    return sum(p.stat().st_size for p in Path(package).rglob("*") if p.is_file())


def account() -> str:
    """The Hugging Face account an upload would come from."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

    try:
        user = HfApi().whoami()
    except (LocalTokenNotFoundError, HfHubHTTPError) as exc:
        raise SubmissionError("not logged in to Hugging Face; run `hf auth login` first") from exc
    if ((user.get("auth") or {}).get("accessToken") or {}).get("role") == "read":
        raise SubmissionError("this Hugging Face token is read-only and cannot open a pull request; run "
                              "`hf auth login --force` and use the browser login or a token of type 'write'")
    return user["name"]


def upload(package: str | os.PathLike, repo: str, policy: Mapping) -> str:
    """Open a pull request with the package on the submissions dataset; returns its URL."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

    slug = re.sub(r"[^a-z0-9]+", "-", f"{policy['organization']}-{policy['name']}".lower()).strip("-") or "policy"
    folder = f"submissions/{slug}-{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    api = HfApi()
    try:
        commit = api.upload_folder(
            repo_id=repo, repo_type="dataset", folder_path=str(package), path_in_repo=folder, create_pr=True,
            commit_message=f"Submit {policy['name']} ({policy['organization']})",
            commit_description=(Path(package) / "leaderboard.md").read_text(encoding="utf-8"),
        )
    except RepositoryNotFoundError as exc:
        raise SubmissionError(f"the submissions dataset {repo} does not exist or is not open yet") from exc
    except HfHubHTTPError as exc:
        raise SubmissionError(f"upload to {repo} failed: {exc}") from exc
    try:  # an upload opens its pull request as a draft
        api.change_discussion_status(repo, commit.pr_num, "open", repo_type="dataset")
    except HfHubHTTPError:
        pass  # the submission is there; a reviewer can still open it
    return commit.pr_url or commit.commit_url
