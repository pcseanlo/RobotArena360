# SimplerEnv: Bridge Tasks

The following four SIMPLER Envs for the BridgeV2 dataset are implemented in `eden.tasks.simpler`.

| Task Config | Image | 
| --- | --- |
| `PutSpoonOnTableClothConfig` | ![](images/bridge_table_spoon.png) | 
| `PutCarrotOnPlateConfig` | ![](images/bridge_table_carrot.png) | 
| `StackGreenCubeOnYellowCube` | ![](images/bridge_table_cube.png) | 
| `PutEggplantInBasket` | ![](images/bridge_sink.png) | 


```bash
python examples/projects/manipulation/simpler/main.py --task stack_green_cube_on_yellow_cube --vis
```

## Run a remote policy

Start the corresponding policy server first, then use one of the launchers from
the repository root:

```bash
# OpenPI-Zero (defaults to stack_green_cube_on_yellow_cube)
bash scripts/run_simpler_open_pi_zero.sh --vis

# Octo: all tasks, using the faster 250 Hz physics / 5 Hz control preset
bash scripts/run_simpler_octo.sh
```

Both scripts accept `TASK`, `HOST`, and `PORT` environment variables. The Octo
launcher runs all four tasks by default and also accepts `EPISODES` and
`REC_DIR`. Its default is 200 steps per episode; set `MAX_STEPS` to change it.
The Octo launcher defaults to the faster `SIM_DT=0.004`, `DECIMATION=50` setup
(5 Hz control). OpenPI-Zero defaults to RobotArena Inf timing:
`SIM_DT=0.005`, `DECIMATION=60`, and `SIM_SUBSTEPS=2` (3.33 Hz control).
Use `SIM_DT=0.002 DECIMATION=100 SIM_SUBSTEPS=1` for the original SIMPLER
timing. Extra arguments such as `--cpu` and `--vis` are passed through to the
client.

For a one-episode OpenPI-Zero A/B run without the nominal virtual end-effector
offset:

```bash
TASK=put_carrot_on_plate EPISODES=1 NO_EE_OFFSET=1 \
  sbatch scripts/run_simpler_open_pi_zero.sbatch
```

Table-task resets place the source first, then rejection-sample the target with
a 5 mm AABB clearance. Placement also keeps Eden's 1 mm support-surface
clearance and clears residual object velocity, preventing initial penetration
from becoming a launch collision on the first simulation step.

Available tasks are:

- `put_carrot_on_plate`
- `put_spoon_on_table_cloth`
- `stack_green_cube_on_yellow_cube`
- `put_eggplant_in_basket`

### Slurm: start the server and client together

The batch launchers initialize the policy server, wait for it to accept
connections, run all four tasks with `.venv/bin/python`, and stop the server
when the job finishes:

```bash
sbatch scripts/run_simpler_open_pi_zero.sbatch
sbatch scripts/run_simpler_octo.sbatch

EPISODES=10 sbatch scripts/run_simpler_open_pi_zero.sbatch
```

Submit from the Eden repository root so Slurm's output paths resolve correctly.
Both jobs default to a sibling `RobotArena` checkout. Set `ROBOTARENA_DIR` when
it is elsewhere. OpenPI-Zero uses its own `.venv`; Octo defaults to the
`simpler_env` Conda environment and can instead use a virtual environment via
`OCTO_PYTHON=/path/to/.venv/bin/python`. Recordings are written beneath
`simpler_eval_recording/open_pi_zero` and `simpler_eval_recording/octo`. Set
`TASK=put_carrot_on_plate` to restrict a batch job to one task.

## Citation
```bibtex
@article{li24simpler,
    title={Evaluating Real-World Robot Manipulation Policies in Simulation},
    author={Xuanlin Li and Kyle Hsu and Jiayuan Gu and Karl Pertsch and Oier Mees and Homer Rich Walke and Chuyuan Fu and Ishikaa Lunawat and Isabel Sieh and Sean Kirmani and Sergey Levine and Jiajun Wu and Chelsea Finn and Hao Su and Quan Vuong and Ted Xiao},
    journal = {arXiv preprint arXiv:2405.05941},
    year={2024}
}
```
