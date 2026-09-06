# Eden fork snapshot

RobotArena360 runs on a branch of [Eden](https://github.com/Kashu7100/Eden) that adds the
DROID policy adapters and placement/welding terms the evaluator imports. Until that branch
is published, this folder is the source of truth:

* `BASE_COMMIT.txt`: upstream commit and remote the branch is based on.
* `eden_working_tree.patch`: `git diff` of the branch against that commit.
* `files/`: the modified files verbatim (same relative paths), plus
  `examples/sysid/droid/sim_twin_config.py`.
* `git_status.txt`: the `git status --short` at snapshot time.

Publish it once:

```bash
cd Eden
git checkout -b robotarena360 <BASE_COMMIT>
git apply /path/to/RobotArena360/eden_fork/eden_working_tree.patch
git add -A && git commit -m "RobotArena360: DROID policy adapters and placement terms"
git remote add fork git@github.com:pcseanlo/Eden.git
git push fork robotarena360
```

`pyproject.toml` pins `eden[nyx,all] @ git+https://github.com/pcseanlo/Eden.git@robotarena360`;
update that line if the branch or fork name differs.
