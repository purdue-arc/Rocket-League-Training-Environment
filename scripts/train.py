"""Train a shared-weight self-play policy (PPO or SAC) on the gameplay reward (goals, touches, keep moving).

Run from the project root with the venv active:
  python scripts/train.py --name ppo2v2 --simple                 # 2v2, perfect information, RL kickoffs, nominal car
  python scripts/train.py --name sac2v2 --simple --algo sac      # the same with soft actor-critic
  python scripts/train.py --name full                            # 3v3, noisy sensors, random cars and starts
  python scripts/train.py --name quick --worlds 64 --iterations 50
  python scripts/train.py --resume runs/ppo2v2/latest.pt --iterations 600
  python scripts/train.py --name shaped --init runs/ppo2v2/latest.pt     # new run starting from trained weights
  python scripts/train.py --resume runs/ppo2v2/latest.pt --reward still=2.0 zeroSum=goal,touch
Then watch it play (team size and modes come from the checkpoint):
  mjpython scripts/watchMatch.py --policy runs/ppo2v2/latest.pt
"""
import argparse
from dataclasses import replace

import torch

from carSoccer.cli import STARTS, addModeArgs, addSettingsArgs, describe, settingsFromArgs
import carSoccer.config as cfg
from carSoccer.learn.runner import Learner, TrainConfig, configFromDict

def overrideAll(parser, section, items: list[str]):
  """KEY=VALUE strings applied to a frozen config section, each value parsed to its field's type."""
  for item in items:
    key, sep, value = item.partition("=")
    if not sep:
      parser.error(f"{item!r} must look like KEY=VALUE")
    try:
      section = cfg.override(section, key.strip(), value)
    except KeyError as e:
      parser.error(str(e))
  return section

def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--name", default=None)
  parser.add_argument("--algo", choices=["ppo", "sac"], default=None)
  parser.add_argument("--simple", action="store_true",
                      help="the neat setup: 2v2, perfect information, RL kickoff spots, nominal car and physics")
  parser.add_argument("--worlds", type=int, default=None)
  parser.add_argument("--steps", type=int, default=None, help="decisions per world per iteration (PPO; SAC: --sac steps=)")
  parser.add_argument("--iterations", type=int, default=None)
  parser.add_argument("--threads", type=int, default=None, help="MuJoCo rollout threads")
  parser.add_argument("--seed", type=int, default=None)
  parser.add_argument("--seconds", type=float, default=None, help="match length (also on --resume)")
  parser.add_argument("--no-noise", action="store_true", help="perfect sensors, but command latency still randomised")
  parser.add_argument("--no-randomize", action="store_true", help="nominal car and physics every match")
  parser.add_argument("--resume", default=None, help="checkpoint to continue from (its config is reused)")
  parser.add_argument("--init", default=None, help="checkpoint whose weights start a new run (fresh optimizer)")
  parser.add_argument("--reward", nargs="+", default=[], metavar="KEY=VALUE",
                      help="override RewardConfig, e.g. --reward still=2.0 zeroSum=goal,touch (also on --resume)")
  parser.add_argument("--ppo", nargs="+", default=[], metavar="KEY=VALUE", help="override PPOConfig, e.g. --ppo entropyCoef=0.01")
  parser.add_argument("--sac", nargs="+", default=[], metavar="KEY=VALUE", help="override SACConfig, e.g. --sac replayRatio=8")
  parser.add_argument("--eval-opponent", default=None, help="random, chase, idle or a checkpoint; best.pt tracks this")
  addModeArgs(parser)
  addSettingsArgs(parser)
  args = parser.parse_args()

  train = TrainConfig()
  if args.resume:
    train = configFromDict(torch.load(args.resume, map_location="cpu", weights_only=False)["config"])
  elif args.simple:
    train = replace(train, teamSize=2, perfect=True, noise=False, scatterProb=0.0, randomize=False)
  overrides = {"name": args.name, "algo": args.algo, "numWorlds": args.worlds, "steps": args.steps,
               "iterations": args.iterations, "nthread": args.threads, "seed": args.seed, "matchSeconds": args.seconds,
               "init": args.init, "evalOpponent": args.eval_opponent, "teamSize": args.team_size,
               "perfect": args.perfect, "scatterProb": STARTS.get(args.starts)}
  train = replace(train, **{k: v for k, v in overrides.items() if v is not None})
  if args.no_noise:
    train = replace(train, noise=False)
  if args.no_randomize:
    train = replace(train, randomize=False)
  train = replace(train, reward=overrideAll(parser, train.reward, args.reward), ppo=overrideAll(parser, train.ppo, args.ppo),
                  sac=overrideAll(parser, train.sac, args.sac))

  settings = settingsFromArgs(args)
  if settings:
    train = replace(train, settings=tuple(train.settings) + tuple(settings))   # stored in the checkpoint
  print(train)
  print(describe(cfg.applySettings(train.settings)[0]))
  Learner(train, resume=args.resume).learn()

if __name__ == "__main__":
  main()
