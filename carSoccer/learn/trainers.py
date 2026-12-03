import torch
from carSoccer.env import SoccerEnv
from carSoccer.learn.collector import Collector, PlayStats
from carSoccer.learn.ppo import PPO, PPOConfig
from carSoccer.learn.sac import SAC, ReplayBuffer, SACConfig
from carSoccer.models.normalizer import RunningStd
from carSoccer.models.policy import AgentModel
from carSoccer.models.sac import SACModel

class Trainer:
  """One algorithm behind the Learner: iterate() plays and learns once, state() / load() carry what a checkpoint
  needs besides the model weights."""
  steps: int                               # decisions per world per iteration

  def iterate(self) -> tuple[dict[str, float], dict[str, float]]:
    """(play statistics, learning metrics) of one iteration."""
    raise NotImplementedError

  def state(self) -> dict:
    raise NotImplementedError

  def load(self, state: dict) -> None:
    raise NotImplementedError

class PPOTrainer(Trainer):
  """On-policy: collect `steps` decisions from every world, then PPO epochs over that batch."""

  def __init__(self, env: SoccerEnv, model: AgentModel, steps: int, cfg: PPOConfig):
    self.steps = steps
    self.ppo = PPO(model, cfg)
    self.collector = Collector(env, model, steps, cfg.gamma, cfg.lam)

  def iterate(self):
    batch, stats = self.collector.collect()
    return stats, self.ppo.update(batch)

  def state(self) -> dict:
    return {"optimizer": self.ppo.optimizer.state_dict(), "returnStd": vars(self.collector.returnStd)}

  def load(self, state: dict) -> None:
    self.ppo.optimizer.load_state_dict(state["optimizer"])
    vars(self.collector.returnStd).update(state["returnStd"])

class SACTrainer(Trainer):
  """Off-policy: every car-decision goes into a replay buffer (self-play, shared weights), then replayRatio times as
  many transitions are sampled for SAC updates. A match that ends on the clock is a truncation, not a terminal state:
  its next observation is the final one, so the critic bootstraps through the whistle. The replay buffer is not
  checkpointed; a resumed run refills it before learning again."""

  def __init__(self, env: SoccerEnv, model: SACModel, cfg: SACConfig):
    self.env, self.model, self.cfg, self.steps = env, model, cfg, cfg.steps
    self.sac = SAC(model, cfg)
    self.N, self.C = env.numWorlds, 2 * env.ctx.carsPerTeam
    self.B = self.N * self.C
    self.obs = env.reset(stagger=True)
    self.buffer = ReplayBuffer(cfg.bufferSize, model.actorInput(self.obs).shape[-1], model.criticInput(self.obs).shape[-1])
    self.returnStd, self.discounted = RunningStd(), torch.zeros(self.B)
    self.stats = PlayStats(env, cfg.steps)

  @torch.no_grad()
  def collect(self) -> int:
    for _ in range(self.steps):
      obs = self.obs
      self.model.updateNormalizers(obs)
      actor, critic = self.model.actorInput(obs), self.model.criticInput(obs)
      action, _ = self.model.sample(actor)
      self.obs, reward, events = self.env.step(action.view(self.N, self.C, 2))
      raw = reward.reshape(self.B)
      done = events["done"].repeat_interleave(self.C)
      terminal = done & ~events["truncated"].repeat_interleave(self.C)   # matches end on the clock: never terminal yet
      self.discounted = self.discounted * self.cfg.gamma * (~done).float() + raw
      self.returnStd.update(self.discounted)
      nextActor, nextCritic = self.model.actorInput(self.obs), self.model.criticInput(self.obs)
      if done.any():                       # a finished match's next observation is its last, not the new kickoff
        final = events["finalObs"].reshape(self.B)
        nextActor = torch.where(done[:, None], self.model.actorInput(final), nextActor)
        nextCritic = torch.where(done[:, None], self.model.criticInput(final), nextCritic)
      self.buffer.add(actor, critic, action, raw, terminal, nextActor, nextCritic)
      self.stats.add(events, raw)
    return self.steps * self.B

  def iterate(self):
    collected = self.collect()
    updates = self.sac.updatesFor(collected, len(self.buffer))
    metrics: dict[str, float] = {}
    for _ in range(updates):
      # rewards scaled to about 1 per decision (return std times 1 - gamma), the scale SAC's temperature expects
      scale = self.returnStd.std * (1 - self.cfg.gamma)
      for k, v in self.sac.update(self.buffer.sample(self.cfg.batchSize), scale).items():
        metrics[k] = metrics.get(k, 0.0) + v / updates
    return self.stats.summary(), {"updates": updates, "bufferFill": len(self.buffer) / self.cfg.bufferSize, **metrics}

  def state(self) -> dict:
    return {"optimizer": {"actor": self.sac.actorOptimizer.state_dict(), "critic": self.sac.criticOptimizer.state_dict(),
                          "alpha": self.sac.alphaOptimizer.state_dict()},
            "returnStd": vars(self.returnStd)}

  def load(self, state: dict) -> None:
    for name, opt in (("actor", self.sac.actorOptimizer), ("critic", self.sac.criticOptimizer), ("alpha", self.sac.alphaOptimizer)):
      opt.load_state_dict(state["optimizer"][name])
    vars(self.returnStd).update(state["returnStd"])
