# Rocket League remake plan

Goal: a simpler, more realistic environment where a couple of training runs give play that looks intelligent.
Every step ends with the test suite passing (`python -m pytest -q`). Status is kept up to date below.

## Steps

| # | Step | Status |
| --- | --- | --- |
| 1 | Rocket League proportions: one scale (m per Unreal unit) sizes the field, goals, ball and car; car speed, acceleration and mass ratio follow RL | done |
| 2 | Enclosed arena: walls up to a roof, so the ball cannot leave; goals stay open boxes with their own roof | done |
| 3 | Team size as a setting (1v1 to 5v5): `--team-size`, stored in checkpoints; kickoff spots from RL | done |
| 4 | Perfect-information mode: true state, no sensor noise, lag, dropouts or command latency (`--perfect`) | done |
| 5 | Standard starts: fixed RL kickoff positions every kickoff (`--starts standard`), alongside scattered and mixed | done |
| 6 | Zero-sum rewards: each reward term is either per-agent or zero-sum (`r_i = x_i - mean(x over opponents)`, so a world's zero-sum rewards add up to exactly 0) | done |
| 7 | Soft Actor-Critic: off-policy learner with replay buffer, twin Q critics and automatic entropy tuning (`--algo sac`), alongside PPO | done |
| 8 | `--simple` preset (2v2, perfect information, standard starts, nominal car and physics) and two 2v2 runs: PPO and SAC | done (runs started) |

## Rocket League values used

All from the RLBot wiki "Useful Game Values" and the RLGym game values cheatsheet (1 uu = 1 cm in game), except the
Octane hitbox, which is the commonly cited community figure.

| Item | RL (uu) | Notes |
| --- | --- | --- |
| Field, back wall to back wall | 10240 | back walls at y = +-5120 |
| Field, side wall to side wall | 8192 | side walls at x = +-4096 |
| Ceiling | 2044 | |
| Corner cut (45 degrees) | 1152 per leg | corner planes meet the axes at +-8064 |
| Goal | 1785.5 wide x 642.775 tall x 880 deep | posts at +-892.755 |
| Ball radius | 91.25 | RLGym (RLBot lists 92.75 from an older version) |
| Octane hitbox | 118.01 x 84.20 x 36.16 | community figure, not on either page |
| Car top speed, no boost | 1410 uu/s | with boost 2300; our cars have no boost |
| Throttle acceleration from rest | about 1600 uu/s^2 | falls to zero at 1410 uu/s, like a DC motor |
| Mass ratio car : ball | 180 : 30 | arbitrary units in game |
| Kickoff spots (blue) | (-2048, -2560), (2048, -2560), (-256, -3840), (256, -3840), (0, -4608) | facing the ball |

The sim's x axis is RL's y (goal to goal); blue defends -x.

### Scale

`scene.rl.scale` metres per uu. The default fits RL's 10240 uu field into the 36 ft (10.97 m) field trained on so far:
0.0010716 m/uu. Everything else follows: car 12.6 x 9.0 x 3.9 cm, ball 19.6 cm across (wider than the car, as in RL),
goals 1.91 x 0.69 x 0.94 m, field 10.97 x 8.78 m, roof 2.19 m, top speed 1.51 m/s (the RL car crosses its field in
about 7 s without boost, and so does ours).

Smaller floor plan (`FIELD_SCALE = 0.4` in config.py): the field's length, width and corner cut are 0.4 of that,
4.39 x 3.51 m, so the cars find the ball often from the start. The goals keep RL's shape at 0.8 of its size (`GOAL_SCALE`):
1.53 x 0.55 x 0.75 m, spanning 1.53 of the 2.53 m of flat end wall. The car, ball
and speeds keep their RL scale. Kickoff spots and scattered starts scale with the field.
Set `FIELD_SCALE = 1` for the full RL field.

Open top: the walls are a fifth of RL's ceiling (0.44 m) with no roof. A ball more than 0.2 m past a wall (beside the
goal mouth for the end walls) is out and restarts with a kickoff. The goals (0.55 m tall) stand a little above
the walls. `ArenaConfig(roof=True, wallHeight=RL_CEILING * UU)` restores the closed box.

Gravity stays at 9.81 m/s^2. RL's 650 uu/s^2 would be 0.70 m/s^2 at this scale: realistic for the game, not for
real cars and balls.

Masses: RL only gives the ratio; the car is 0.3 kg and the ball 0.05 kg (a small RC car and a foam ball).

## How to run

```
python scripts/train.py --name ppo2v2 --simple                  # 2v2, PPO
python scripts/train.py --name sac2v2 --simple --algo sac       # 2v2, SAC
mjpython scripts/watchMatch.py --policy runs/ppo2v2/latest.pt   # team size and modes come from the checkpoint
```

## Decisions and notes

- The ball-out rule stays as a safety net; with the roof it should never fire.
- Reward weights per second were rescaled for the slower, smaller car (see `RewardConfig`).
- SAC divides rewards by the running return std times (1 - gamma), so a decision's reward is about 1: with the
  return std alone the entropy bonus drowned the reward and SAC took 80 iterations to learn full throttle, with this
  scale it takes 10. The replay buffer is not saved in checkpoints; a resumed SAC run refills it first.
- The scripted chaser now aims at a point behind the ball that slides onto the ball as it closes in. The small car
  turns tightly enough to orbit a fixed aim point forever.
- Idle now means slower than 0.1 m/s (7% of top speed), down from 0.3 m/s for the old 4.5 m/s car.

## First runs (2026-12-03)

Both `--simple` (2v2, perfect information, standard kickoffs, nominal car), started together on the 11-core laptop:

| Run | Command | Early result |
| --- | --- | --- |
| `runs/ppo2v2` | `python scripts/train.py --name ppo2v2 --simple --worlds 384 --threads 5` | iteration 33: idle 9%, 3.4 touches per car-minute and rising |
| `runs/sac2v2` | `python scripts/train.py --name sac2v2 --simple --algo sac --worlds 256 --threads 5` | iteration 106: idle 1%, 0.4 touches per car-minute |
