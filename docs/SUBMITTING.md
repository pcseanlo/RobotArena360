# Submitting to the leaderboard

`ra360 submit` checks a finished benchmark run, packages it, and opens a pull request with it on
the submissions dataset on Hugging Face. Entries appear on the
[leaderboard](https://robotarena360.github.io/leaderboard/) after review.

> **Status:** the submissions dataset is not open yet. Until it is, use `--dry-run`: it runs every
> check and builds the package without uploading anything.

## Steps

```bash
# 1. the full benchmark, with the shipped settings: 20 scenes x 6 episodes
ra360 run --policy <name> --run-name leaderboard

# 2. check and package it; uploads nothing
ra360 submit results/leaderboard/<name> --dry-run

# 3. submit it (free Hugging Face account; log in once)
hf auth login
ra360 submit results/leaderboard/<name>
```

The browser login is the simplest. A pasted token must be of type **write**: a read-only token cannot
open a pull request. `ra360 submit` uses the saved login; the token is not part of the upload.

Step 3 asks for the policy name, the organization, the checkpoint URL (or `closed`) and whether the
policy was trained or tuned on the benchmark scenes. It shows what it will upload and where, and waits
for you to type `yes`. To skip the questions, pass `--name`, `--organization`, `--checkpoint` and
`--trained-on-scenes yes|no`, plus `--yes`. `--paper`, `--code` and `--notes` are optional.

A run may be split over several jobs that share a `--run-name`. All parts must use the same commit,
simulator versions and settings.

After you submit, a bot repeats the checks and comments the result on your pull request, normally
within an hour or two. If it finds errors, update the pull request, which is then checked again, or
submit again and close the old one. A maintainer reviews submissions that pass.

## Rules

- One policy, with the same checkpoint and settings for every scene.
- No scripted actions and no per-scene prompts, settings or checkpoints.
- Do not remove, repeat or select episodes by their outcome. The first 6 episodes of each scene, in
  recording order, are the ones that count; later ones are ignored.
- Use the simulator and scene files of the current leaderboard version, listed in
  `configs/leaderboard.yaml`: the Eden submodule as shipped and the released scene assets. A new
  policy may add its adapter under `eden/extensions/policies/`.
- Leave `configs/benchmark_default.yaml` unchanged. Settings under `policy.<name>` are yours to choose
  and are published with the entry.

## What is checked

The command recomputes every score from the recorded trajectories. It ignores `*_score.json`,
`summary.json` and the verdict in the file names.

| Blocks the submission | Published as a note |
|---|---|
| A benchmark scene with fewer than 6 episodes | Episodes that were recorded but are no longer in the folder |
| A physics, rendering or episode setting that differs from the benchmark, in the config or as recorded by the simulator | Episodes beyond the first 6 |
| An Eden, Genesis or Nyx version, or a scene file, that is not the leaderboard's | Changed or added policy code in Eden (file names only) |
| `extra_args`, which can override any benchmark flag | Policy settings that differ from the shipped config |
| An episode with no run manifest covering it, or an unknown RobotArena360 or Eden commit | Local RobotArena360 changes (file names only), or a commit that is not in the official history |
| Parts of the run made with different versions, settings or scene files | A `_score.json` that disagrees with its trajectory |
| Objects or arm starting more than 1 mm / 0.001 rad apart between episodes of a scene | Missing main-camera videos |
| Duplicate, incomplete or unreadable trajectories | |

These checks cannot catch someone who edits the manifest to hide removed episodes, or who submits
trajectories that did not come from the simulator. Only a re-run of the policy can.

**Run manifests.** `ra360 run` writes `run_manifest_<stamp>.json` with the commits, package versions,
GPU, merged config, a hash of each scene's files, and when each scene ran. Runs made before this file
existed cannot be submitted.

## What is uploaded

The package is written to `results/<run>/<policy>_submission/`, so you can look through it first:

| File | Content |
|---|---|
| `submission.json` | Policy details, results, episode counts, notes |
| `episodes.csv`, `summary.json`, `leaderboard.md` | Re-scored results |
| `run_manifest_*.json` | How the run was made, without the server address and output folder |
| `<scene>_<stamp>_<model>/*_sim_stats.npz` | Trajectories, about 2.5 MB per episode |
| `<scene>_<stamp>_<model>/*_main.mp4` | Main-camera video, about 12 MB per episode (`--no-videos` leaves them out) |
| `SHA256SUMS` | Checksums of all of the above |

Absolute paths are cut to their file name, because they reveal account and machine names. The upload
is public and shows your Hugging Face account.

## For reviewers

Repeat every check on a package somebody else built, plus its checksums and claimed results. It needs
no GPU or simulator, only this package and the scene metadata:

```bash
ra360 submit --verify path/to/package
ra360 submit --verify path/to/package --accepted path/to/submissions   # also look for copied trajectories
```

`--accepted` is a folder of earlier packages; their `submission.json` files are enough. It finds
trajectories that are identical to earlier ones, not slightly altered copies.

Run it from a clean checkout: the benchmark settings and rubric it compares against are the ones in
your checkout. Packages are untrusted input; trajectories are read with pickling disabled.

### The review bot

`.github/workflows/review-submissions.yml` runs `python -m robotarena360.submission_bot` every hour. It
checks each open pull request once per commit and comments what `--verify` printed. It also refuses
pull requests that do anything but add one folder under `submissions/`, and compares trajectories
with those of accepted submissions and of open ones that passed. It never merges or closes anything.
A pass does not replace the review: look at the notes, the videos and the policy details, and trust
only comments from the bot's own account.

To switch it on:

1. Create a [fine-grained token](https://huggingface.co/settings/tokens/new?tokenType=fineGrained&displayName=ra360-review-bot&repos=dataset:pcseanlo/RobotArena360_Submissions&repoPermissions=repo.content.read&repoPermissions=discussion.write)
   (the link fills in the form) for the submissions dataset only, with read access to its contents and
   permission to interact with discussions. Do not give it write access to contents.
2. Save it as the repository secret `SUBMISSIONS_HF_TOKEN` on GitHub (Settings > Secrets and variables >
   Actions).
3. Under Actions > Review submissions, choose *Run workflow*. Entering a pull request number checks it
   again even if it was checked before.

Without the secret the workflow does nothing. Comments appear under the account that owns the token.
A check that cannot finish makes the workflow fail, and GitHub emails whoever last changed its
schedule. GitHub pauses scheduled workflows in public repositories after 60 days without activity;
the Actions page has a button to resume.

To try it locally without posting: `python -m robotarena360.submission_bot --dry-run`.
