import torch
from tensordict import TensorDict
from carSoccer.env import SoccerEnv
from carSoccer.learn.ppo import gae
from carSoccer.models.normalizer import RunningStd
from carSoccer.models.policy import AgentModel

IDLE_SPEED = 0.1                           # m/s; a car slower than this counts as idle (7% of the default top speed)

class PlayStats:
  """What the cars are doing, summed over `steps` decisions of every world and turned into per-minute rates, so runs
  compare across world counts and algorithms."""

  def __init__(self, env: SoccerEnv, steps: int):
    self.env, self.steps = env, steps
    self.N, self.B = env.numWorlds, env.numWorlds * 2 * env.ctx.carsPerTeam
    self.reset()

  def reset(self) -> None:
    self.stats = {"touch": 0.0, "goal": 0.0, "rewardRaw": 0.0, "ballSpeed": 0.0, "approach": 0.0, "matches": 0.0,
                  "stall": 0.0, "idle": 0.0, "carSpeed": 0.0, "parts": {}}

  def add(self, events: TensorDict, raw: torch.Tensor) -> None:
    stats, state, terms = self.stats, self.env.state, events["rewardTerms"]
    stats["touch"] += terms["newTouch"].sum().item()
    for key, part in events["rewardParts"].items():
      stats["parts"][key] = stats["parts"].get(key, 0.0) + part.sum().item()
    speed = state["car", "vel"][..., :2].norm(dim=-1)
    stats["idle"] += (speed < IDLE_SPEED).float().mean().item()
    stats["carSpeed"] += speed.mean().item()
    stats["goal"] += events["goal"].sum().item()
    stats["rewardRaw"] += raw.sum().item()
    stats["matches"] += events["done"].sum().item()
    stats["stall"] += events["ballStall"].sum().item()
    stats["ballSpeed"] += state["ball", "vel"][:, :2].norm(dim=-1).mean().item()
    toBall = state["ball", "pos"][:, None, :2] - state["car", "pos"][..., :2]
    toBall = toBall / toBall.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    stats["approach"] += (state["car", "vel"][..., :2] * toBall).sum(-1).mean().item()

  def summary(self) -> dict[str, float]:
    """Per-minute rates are per car (touches) or per world (goals). Resets the sums."""
    stats, minutes = self.stats, self.steps * self.env.actionRepeat * self.env.ctx.dt / 60
    out = {
      "touchesPerCarMin": stats["touch"] / (self.B * minutes),
      "goalsPerWorldMin": stats["goal"] / (self.N * minutes),
      "stallsPerWorldMin": stats["stall"] / (self.N * minutes),
      "rewardPerCarMin": stats["rewardRaw"] / (self.B * minutes),
      "ballSpeed": stats["ballSpeed"] / self.steps,
      "approachSpeed": stats["approach"] / self.steps,
      "matchesFinished": stats["matches"],
      "idleFrac": stats["idle"] / self.steps,                       # share of car-decisions slower than IDLE_SPEED
      "carSpeed": stats["carSpeed"] / self.steps,
      # each reward part, summed, per car-minute: what is actually driving behaviour
      **{f"r_{k}": v / (self.B * minutes) for k, v in stats["parts"].items()},
    }
    self.reset()
    return out

class Collector:
  """Runs `steps` decisions across every world and returns a (T, B) rollout, B = N * 2P cars. Self-play: every car is
  the learner, with shared weights. Rewards are divided by a running std of the discounted return; a match that ends
  on the clock is bootstrapped with gamma * V(final observation)."""

  def __init__(self, env: SoccerEnv, model: AgentModel, steps: int, gamma: float, lam: float):
    self.env, self.model, self.steps, self.gamma, self.lam = env, model, steps, gamma, lam
    self.N, self.C = env.numWorlds, 2 * env.ctx.carsPerTeam
    self.B = self.N * self.C
    self.obs = env.reset(stagger=True)
    self.returnStd = RunningStd()
    self.discounted = torch.zeros(self.B)
    self.stats = PlayStats(env, steps)

  @torch.no_grad()
  def collect(self) -> tuple[TensorDict, dict[str, float]]:
    rows = []
    for _ in range(self.steps):
      obs = self.obs
      self.model.updateNormalizers(obs)
      out = self.model(obs)
      action = out.dist.sample()
      self.obs, reward, events = self.env.step(action.view(self.N, self.C, 2))

      raw = reward.reshape(self.B)
      done = events["done"].repeat_interleave(self.C)
      truncated = events["truncated"].repeat_interleave(self.C)
      self.discounted = self.discounted * self.gamma * (~done).float() + raw
      self.returnStd.update(self.discounted)
      r = raw / self.returnStd.std
      if truncated.any():                  # outside the env step, so this sync is fine
        finalValue = self.model.value(events["finalObs"].reshape(self.B))
        r = r + self.gamma * finalValue * truncated.float()

      rows.append(TensorDict({
        "obs": obs, "action": action, "logProb": out.dist.log_prob(action).sum(-1), "value": out.value,
        "reward": r, "done": done,
      }, batch_size=[self.B]))
      self.stats.add(events, raw)

    batch = torch.stack(rows)
    lastValue = self.model.value(self.obs)
    batch["advantage"], batch["return"] = gae(batch["reward"], batch["value"], batch["done"], lastValue, self.gamma, self.lam)
    return batch, self.stats.summary()
