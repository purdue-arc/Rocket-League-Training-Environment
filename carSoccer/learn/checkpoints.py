import torch, carSoccer.config as cfg
from dataclasses import dataclass, replace
from carSoccer.env import SoccerEnv, makeEnv
from carSoccer.learn.ppo import PPOConfig
from carSoccer.learn.sac import SACConfig
from carSoccer.models.policy import AgentModel, ModelSpec
from carSoccer.models.sac import SACModel, SACSpec

@dataclass(frozen=True)
class TrainConfig:
  name: str = "selfplay"
  algo: str = "ppo"                        # "ppo" (on-policy) or "sac" (off-policy, replay buffer)
  numWorlds: int = 256
  steps: int = 64                          # decisions per world per rollout
  iterations: int = 0                      # 0 = no limit: train until stopped (latest.pt is saved every iteration)
  seed: int = 0
  nthread: int | None = None               # MuJoCo rollout threads; default cores - 2
  torchThreads: int = 4
  matchSeconds: float = 60.0               # long enough that a few early touches cannot carry a car parked to full time
  teamSize: int = 3                        # cars per team, 1 to 5
  scatterProb: float = 1.0                 # chance a kickoff is a scattered start; 0 = RL kickoff spots every time
  randomize: bool = True                   # car variant and physics per match
  noise: bool = True                       # realistic sensors for the actor; the critic sees the truth
  perfect: bool = False                    # every agent sees the true state, no command latency (overrides noise)
  init: str | None = None                  # checkpoint whose weights start this run (optimizer and reward scale start fresh)
  settings: tuple[str, ...] = ()           # config overrides ("car.mass=5", "ball.radius=0.2", ...) the env is built with
  evalEvery: int = 10                      # iterations between evaluations; the best one is kept as best.pt
  evalOpponent: str = "chase"              # random, chase, idle or a checkpoint
  evalWorlds: int = 32
  evalMatches: int = 64                    # 10 s matches have few goals, so fewer than this makes best.pt mostly luck
  outDir: str = "runs"
  model: ModelSpec = ModelSpec()
  ppo: PPOConfig = PPOConfig()
  sacModel: SACSpec = SACSpec()
  sac: SACConfig = SACConfig()
  reward: cfg.RewardConfig = cfg.RewardConfig()

def known(cls, d: dict) -> dict:
  """Keep only the fields cls still has, so checkpoints saved before a field was renamed or removed still load."""
  return {k: tuple(v) if isinstance(v, list) else v for k, v in d.items() if k in cls.__dataclass_fields__}

def configFromDict(d: dict) -> TrainConfig:
  """TrainConfig from a checkpoint's saved dict; fields added since it was saved take their defaults, fields since
  removed are dropped."""
  d = known(TrainConfig, d)
  d["model"] = ModelSpec(**known(ModelSpec, d["model"]))
  d["ppo"] = PPOConfig(**known(PPOConfig, d["ppo"]))
  d["sacModel"] = SACSpec(**known(SACSpec, d.get("sacModel", {})))
  d["sac"] = SACConfig(**known(SACConfig, d.get("sac", {})))
  d["reward"] = cfg.RewardConfig(**known(cfg.RewardConfig, d["reward"]))
  return TrainConfig(**d)

def buildEnv(train: TrainConfig, numWorlds: int | None = None, observe: bool = True, nthread: int | None = None, **overrides) -> SoccerEnv:
  scene, game, reward = cfg.applySettings(train.settings, game=replace(cfg.GameConfig(), matchSeconds=train.matchSeconds),
                                          reward=train.reward)
  kwargs = dict(sceneCfg=scene, game=game, scatterProb=train.scatterProb, randomize=train.randomize, noise=train.noise,
                seed=train.seed, nthread=train.nthread if nthread is None else nthread, observe=observe,
                rewardWeights=reward, perfect=train.perfect, teamSize=train.teamSize)
  kwargs.update(overrides)
  return makeEnv(numWorlds or train.numWorlds, **kwargs)

def buildModel(env: SoccerEnv, train: TrainConfig) -> AgentModel | SACModel:
  if train.algo == "sac":
    return SACModel(env.obsBuilder.spec, env.ctx.carsPerTeam, train.sacModel)
  if train.algo != "ppo":
    raise ValueError(f"unknown algo {train.algo!r}; choose ppo or sac")
  return AgentModel(env.obsBuilder.spec, env.ctx.carsPerTeam, train.model)

def loadCheckpoint(path: str) -> dict:
  return torch.load(path, map_location="cpu", weights_only=False)

def loadPolicy(path: str, env: SoccerEnv) -> AgentModel | SACModel:
  """Model from a checkpoint, for watching or evaluation."""
  ckpt = loadCheckpoint(path)
  model = buildModel(env, configFromDict(ckpt["config"]))
  model.load_state_dict(ckpt["model"])
  return model.eval()

def playModes(path: str | None) -> dict:
  """How a checkpoint was trained, for watching or evaluating it the same way: team size, starts, information mode,
  randomisation and scene settings. Defaults (3v3, standard starts, perfect sensors, nominal car) for anything else."""
  train = configFromDict(loadCheckpoint(path)["config"]) if path and path.endswith(".pt") else None
  if train is None:
    return {"teamSize": cfg.SceneConfig().carsPerTeam, "scatterProb": 0.0, "perfect": False, "noise": False,
            "randomize": False, "settings": ()}
  return {"teamSize": train.teamSize, "scatterProb": train.scatterProb, "perfect": train.perfect, "noise": train.noise,
          "randomize": train.randomize, "settings": tuple(train.settings)}
