# Rocket-League-Training-Environment

## Installation

Requires **Python 3.10 or newer** (developed on 3.12) and git.

### 1. Clone

```bash
git clone https://github.com/purdue-arc/Rocket-League-Training-Environment.git
cd Rocket-League-Training-Environment
```

### 2. Create and activate a virtual environment

macOS / Linux:

```bash
python3.12 -m venv .rlSimEnv
source .rlSimEnv/bin/activate
```

Check that the venv's Python is the one running:

```bash
which python        # Windows: where python
python --version    # must be 3.10+
```

`which python` must point inside `.rlSimEnv`. Activate the venv again in every new terminal.

### 3. Install dependencies and the package

```bash
python -m pip install --upgrade pip
pip install -r requirements.lock.txt
pip install -e . --no-deps
```

- `requirements.lock.txt` installs the exact versions the project was tested with.
- `pip install -e .` installs `carSoccer` in editable mode: changes to the source take effect without reinstalling.
- `--no-deps` stops pip from re-resolving packages the lock file already pinned.

### 4. Verify

```bash
python -c "import carSoccer, mujoco, torch, tensordict; print('ok')"
pytest -v
```

### Troubleshooting

- **"Defaulting to user installation because normal site-packages is not writeable"**: the venv is not active. Re-run the activate command and check `which python`.
- **Conda users:** run `conda deactivate` first, or `conda config --set auto_activate_base false`, so conda's Python doesn't shadow the venv's. If `python3.12` resolves to Anaconda, create the venv with Homebrew's Python by full path: `"$(brew --prefix python@3.12)/bin/python3.12" -m venv .rlSimEnv`.
- **Moved or renamed the project folder?** Venvs can't be moved. Delete `.rlSimEnv` and repeat steps 2–3.
- **A pinned version fails to install on your OS** (the lock file was generated on macOS): install from the project's declared dependencies instead with `pip install -e ".[dev]"`.

### Maintainers: adding a dependency

1. `pip install -e ".[dev]"`
2. `pip freeze --exclude-editable > requirements.lock.txt`
3. Commit `requirements.lock.txt`.

## Run

The scene keeps Rocket League's proportions: goals, ball and an Octane-sized car, scaled so RL's field would be
36 ft long. The floor plan is 0.4 of that (4.39 x 3.51 m; `FIELD_SCALE` in config.py) with goals of RL's shape at 0.8 of its size (1.53 x 0.55 x 0.75 m), so
the cars meet the ball often. The walls are low (0.44 m, a fifth of RL's ceiling) with an open top; a ball cleared over a wall is out and
restarts with a kickoff. Details and the
source of every number: `notes/rocketLeaguePlan.md`.

Watch a match in the MuJoCo viewer (on macOS the viewer must be started with `mjpython`, which the venv provides):

```bash
mjpython scripts/watchMatch.py                       # random drivers, 3v3, RL kickoff spots
mjpython scripts/watchMatch.py --policy chase --team-size 2   # scripted ball-chasing bots, 2v2
mjpython scripts/watchMatch.py --starts scattered    # random positions mid-play (or mixed)
mjpython scripts/watchMatch.py --randomize --noise   # new car variant and physics each match, noisy sensors
```

Running it with plain `python` (or the editor's Run button) relaunches it under `mjpython` automatically.

Train a policy (self-play, one shared network for every car) with PPO or SAC, and watch or evaluate it:

```bash
python scripts/train.py --name ppo2v2 --simple               # 2v2, perfect information, RL kickoffs, nominal car
python scripts/train.py --name sac2v2 --simple --algo sac    # the same with soft actor-critic
python scripts/train.py --name full --team-size 3            # noisy sensors, random cars and physics, scattered starts
python scripts/train.py --resume runs/ppo2v2/latest.pt --iterations 600
mjpython scripts/watchMatch.py --policy runs/ppo2v2/latest.pt                  # plays the way it trained
mjpython scripts/watchMatch.py --policy runs/ppo2v2/latest.pt --opponent chase
python scripts/evaluate.py runs/ppo2v2/latest.pt --opponent chase
```

Modes (train, watch and evaluate): `--team-size 1..5`, `--starts standard|scattered|mixed`, `--perfect` (true game
state, no sensor noise, lag or dropouts, no command latency), `--no-randomize`, `--no-noise`. A checkpoint remembers
its modes, so watching or evaluating it needs no flags.

Watch training progress live in your browser (reads `runs/*/progress.csv` and `eval.csv`, nothing is uploaded):

```bash
python scripts/dashboard.py          # http://127.0.0.1:8050
```

The reward (`RewardConfig`): +100 to every car of the scoring team, +3 per new ball touch, a small per-second cost for
sitting still (0.1, a nudge only: a big one taught driving in circles) and a larger one for driving away from the ball. Each term is either per agent or zero-sum (`zeroSum`, default
`goal`): a zero-sum term pays each car its own value minus the opposing team's mean, so the conceding team loses
exactly what the scorers gain. Change it with `--reward zeroSum=goal,touch` or `--reward zeroSum=none`.

Other scripts:

```bash
python scripts/bench.py --worlds 256 --threads 1 4 9    # env steps per second (--realistic adds randomisation and noise)
python scripts/restitutionSweep.py                      # the M0 contact experiments
```

Tests: `python -m pytest -v` from the repo root. Test files are named `test*.py` (camelCase, configured in `pyproject.toml`).
