"""Watch a match in the MuJoCo viewer.

Run from the project root with the venv active. On macOS the viewer needs mjpython:
  mjpython scripts/watchMatch.py                    # random drivers, RL kickoffs, 3v3
  mjpython scripts/watchMatch.py --team-size 2 --perfect --starts standard   # any team size and mode
  mjpython scripts/watchMatch.py --policy runs/ppo2v2/latest.pt   # team size, starts, sensors and scene as it trained
  mjpython scripts/watchMatch.py --policy chase     # scripted ball-chasing bots
  mjpython scripts/watchMatch.py --scatter 1.0      # random kickoff positions
  mjpython scripts/watchMatch.py --randomize --noise   # random car variant and physics per match, noisy sensors
  mjpython scripts/watchMatch.py --policy runs/selfplay/latest.pt                    # a trained policy, both teams
  mjpython scripts/watchMatch.py --policy runs/selfplay/latest.pt --opponent chase   # trained blue vs scripted orange
  mjpython scripts/watchMatch.py --policy runs/aimed/best.pt --car-scale 0.5 --set ball.mass=1 arena.goalWidth=2
                                   # try environment settings: any config field via --set, sizes via --car/ball-scale
On Linux / Windows plain `python` works.

The viewer shows world 0. It steps one control tick per frame (action repeat 1) so motion is smooth at 50 Hz;
training uses the config's action repeat. A table in the top-left corner shows each car's reward so far this match,
split into its parts; team totals are printed at every goal and at full time.
"""
import argparse, os, sys, time
from dataclasses import replace

import mujoco, mujoco.viewer

def relaunchUnderMjpython() -> None:
  """macOS's viewer only runs under mjpython; if started with plain python (e.g. the editor's Run button), re-exec."""
  if sys.platform != "darwin" or mujoco.viewer._MJPYTHON is not None:
    return
  mjpython = os.path.join(os.path.dirname(sys.executable), "mjpython")
  if not os.path.exists(mjpython):
    sys.exit("the viewer needs mjpython on macOS; install mujoco in this environment and run: mjpython scripts/watchMatch.py")
  os.execv(mjpython, [mjpython, os.path.abspath(__file__), *sys.argv[1:]])

import carSoccer.config as cfg
from carSoccer.cli import STARTS, addModeArgs, addSettingsArgs, describe as describeScene, settingsFromArgs
from carSoccer.env import makeEnv
from carSoccer.learn.checkpoints import playModes
from carSoccer.learn.play import makeController, teamActions

def main():
  relaunchUnderMjpython()
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--policy", default="random", help="blue team: random, chase, idle or a checkpoint .pt")
  parser.add_argument("--opponent", default=None, help="orange team, same choices; default: same as --policy")
  parser.add_argument("--scatter", type=float, default=None, help="probability of a scattered kickoff (or --starts)")
  parser.add_argument("--speed", type=float, default=1.0, help="playback speed, 1 = real time")
  parser.add_argument("--randomize", action="store_true", default=None, help="draw a car variant and physics per match")
  parser.add_argument("--noise", action="store_true", default=None, help="realistic sensor noise (what the bots see)")
  parser.add_argument("--seed", type=int, default=0)
  addModeArgs(parser)
  addSettingsArgs(parser)
  args = parser.parse_args()

  modes = playModes(args.policy)                # a checkpoint plays the way it trained, unless a flag says otherwise
  pick = lambda value, key: modes[key] if value is None else value
  scatter = args.scatter if args.scatter is not None else STARTS[args.starts] if args.starts else modes["scatterProb"]
  scene, game, reward = cfg.applySettings(list(modes["settings"]) + settingsFromArgs(args))
  print(describeScene(scene))
  # one tick per frame, so every controller holds its decision for the action repeat it was built for
  hold = game.actionRepeat
  env = makeEnv(1, sceneCfg=scene, game=replace(game, actionRepeat=1), scatterProb=scatter,
                randomize=pick(args.randomize, "randomize"), noise=pick(args.noise, "noise"), seed=args.seed, nthread=0,
                rewardWeights=reward, perfect=pick(args.perfect, "perfect"), teamSize=pick(args.team_size, "teamSize"))
  blue = makeController(args.policy, env, hold)
  orange = blue if args.opponent in (None, args.policy) else makeController(args.opponent, env, hold)

  obs = env.reset()
  model = env.engine.backend.models[0]       # world 0's own model, so the viewer shows its car variant
  data = mujoco.MjData(model)
  frame = env.engine.dt / args.speed
  P = env.ctx.carsPerTeam
  names = [f"{team}{i}" for team in ("blue", "orange") for i in range(P)]
  partNames = ["goal", "touch", "still", "retreat"]
  carReward = {k: [0.0] * 2 * P for k in partNames}       # running sum of each reward part per car, this match

  def clearRewards():
    for k in partNames:
      carReward[k] = [0.0] * 2 * P

  def teamTotals():
    total = [sum(carReward[k][c] for k in partNames) for c in range(2 * P)]
    return sum(total[:P]), sum(total[P:])

  def rewardTable():
    header = "car      total   " + "  ".join(f"{k:>8}" for k in partNames)
    rows = [f"{names[c]:<8} {sum(carReward[k][c] for k in partNames):+7.1f}   "
            + "  ".join(f"{carReward[k][c]:+8.1f}" for k in partNames) for c in range(2 * P)]
    return "\n".join([header] + rows)

  def describe():
    p = env.state["params"]
    print(f"Match: car variant {p['variant'][0].item()}, floor friction {p['floorFriction'][0].item():.2f}, "
          f"ball {p['ballMass'][0].item():.3f} kg, latency {p['latency'][0].item()} ticks")

  describe()

  with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = (0, 0, 0)
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 11.0, 90.0, -50.0
    while viewer.is_running():
      start = time.perf_counter()
      actions = blue(env.state, obs)
      actions = teamActions(actions, actions if orange is blue else orange(env.state, obs), env.ctx.carsPerTeam)
      obs, reward, events = env.step(actions)
      data.qpos[:] = env.engine.backend.qpos[0].numpy()
      data.qvel[:] = env.engine.backend.qvel[0].numpy()
      data.time = (env.state["clock"][0].item() + 1) * env.engine.dt   # never 0 here, so a viewer reset shows up as 0
      mujoco.mj_forward(model, data)
      viewer.sync()

      if data.time == 0:                     # the viewer's Reset button (or Backspace) cleared its data: restart the match
        obs = env.reset()
        clearRewards()
        print("Reset: new match from kickoff")
        describe()
        continue

      for k in partNames:
        values = events["rewardParts", k][0].tolist()
        carReward[k] = [a + b for a, b in zip(carReward[k], values)]
      viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT, rewardTable(), None))
      if events["goal"][0].any():
        blueGoals, orangeGoals = env.state["score"][0].tolist()
        blueReward, orangeReward = teamTotals()
        print(f"GOAL  blue {blueGoals} - {orangeGoals} orange   team reward so far: blue {blueReward:+.1f}, orange {orangeReward:+.1f}")
      if events["done"][0]:
        blueGoals, orangeGoals = events["finalState", "score"][0].tolist()
        blueReward, orangeReward = teamTotals()
        print(f"Full time  blue {blueGoals} - {orangeGoals} orange   team reward: blue {blueReward:+.1f}, orange {orangeReward:+.1f}")
        print(rewardTable())
        clearRewards()
        describe()
      time.sleep(max(0.0, frame - (time.perf_counter() - start)))

  env.close()

if __name__ == "__main__":
  main()
