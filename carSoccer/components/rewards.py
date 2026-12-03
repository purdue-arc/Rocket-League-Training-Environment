import torch, carSoccer.config as cfg
from tensordict import TensorDict
from torch import Tensor
from carSoccer.components.ctx import Ctx
from carSoccer.engine.base import GameState, StepEvents

# pure terms: one decision's events and the state at its end -> (N, 2P) per car, unweighted

def touchStart(touch: Tensor, prevTouch: Tensor, apart: Tensor | None = None, cooldown: float = 0.0) -> Tensor:
  """1 for a car that touches the ball this decision but did not last decision, and (with a cooldown) had gone
  cooldown seconds without touching it. Counting new touches, not ticks in contact, stops cars farming reward by
  parking against the ball; the cooldown stops them farming it by jittering against the ball."""
  new = touch & ~prevTouch
  if apart is not None:                                                     # s off the ball before this decision
    new = new & (apart >= cooldown)
  return new.float()

def teamScored(goal: Tensor, team: Tensor) -> Tensor:
  """goal (N, 2) [blue scored, orange scored] -> 1 for every car whose team scored."""
  return goal[:, team].float()

def zeroSum(x: Tensor, carsPerTeam: int) -> Tensor:
  """(N, 2P) -> (N, 2P): each car's value minus the opposing team's mean, so every world's row adds up to exactly 0
  (a team's gain is the other's loss)."""
  teamMean = x.view(x.shape[0], 2, carsPerTeam).mean(-1)                    # (N, 2) blue, orange
  return x - teamMean.flip(-1).repeat_interleave(carsPerTeam, -1)

def inverseSpeed(state: GameState, minSpeed: float) -> Tensor:
  """1 / ground speed, s/m, with speed floored at minSpeed so a parked car gives a finite 1 / minSpeed."""
  return 1 / state["car", "vel"][..., :2].norm(dim=-1).clamp_min(minSpeed)

def retreatSpeed(state: GameState) -> Tensor:
  """How fast each car drives away from the ball, m/s, (N, 2P): its ground velocity along the line from the ball,
  clipped at 0. Only the car's own motion counts, so the ball flying off after a hit is not retreating."""
  toBall = state["ball", "pos"][:, None, :2] - state["car", "pos"][..., :2]
  toBall = toBall / toBall.norm(dim=-1, keepdim=True).clamp_min(1e-6)
  return -(state["car", "vel"][..., :2] * toBall).sum(-1).clamp(max=0)

TERMS = ("goal", "touch", "still", "retreat")

class GameplayReward:
  """Per-car reward, kept to a few ideas: +goal to the scoring team; +touch for every new touch; and, per second,
  -still / speed so sitting still always costs, and -retreat per m/s driven away from the ball (driving toward it pays
  nothing, so circling cannot earn back what it loses). Terms named in weights.zeroSum are paid zero-sum (mine minus
  the opponents' mean): with the default ("goal",) the conceding team loses what the scorers gain."""

  def __init__(self, numWorlds: int, ctx: Ctx, decisionSeconds: float, weights: cfg.RewardConfig = cfg.RewardConfig()):
    P = ctx.carsPerTeam
    unknown = set(weights.zeroSum) - set(TERMS)
    if unknown:
      raise ValueError(f"zeroSum names unknown reward terms {sorted(unknown)}; choose from {TERMS}")
    self.weights, self.seconds, self.P = weights, decisionSeconds, P
    self.team = torch.arange(2 * P, device=ctx.device) // P                  # (2P,) 0 blue, 1 orange
    self.prevTouch = torch.zeros(numWorlds, 2 * P, dtype=torch.bool, device=ctx.device)
    self.apart = torch.full((numWorlds, 2 * P), weights.touchCooldown, device=ctx.device)   # s each car has been off the ball

  def reset(self, newMatch: Tensor, kickoff: Tensor | None = None, state: GameState | None = None) -> None:
    """Restarted worlds (new match or kickoff) forget last decision's touches, so the first touch after counts."""
    restart = newMatch if kickoff is None else newMatch | kickoff
    self.prevTouch = self.prevTouch & ~restart[:, None]
    self.apart = torch.where(restart[:, None], self.weights.touchCooldown, self.apart)

  def __call__(self, events: StepEvents, state: GameState) -> tuple[Tensor, TensorDict, TensorDict]:
    """(reward (N, 2P), unweighted terms, weighted parts). The parts sum to the reward, for logging and display."""
    w, dt = self.weights, self.seconds
    terms = TensorDict({
      "goal": teamScored(events["goal"], self.team),
      "newTouch": touchStart(events["ballTouch"], self.prevTouch, self.apart, w.touchCooldown),
      "still": inverseSpeed(state, w.stillMinSpeed),
      "retreat": retreatSpeed(state),
    }, batch_size=events.batch_size)
    parts = {
      "goal": w.goal * terms["goal"],
      "touch": w.touch * terms["newTouch"],
      "still": -w.still * dt * terms["still"],
      "retreat": -w.retreat * dt * terms["retreat"],
    }
    parts = TensorDict({k: zeroSum(v, self.P) if k in w.zeroSum else v for k, v in parts.items()}, batch_size=events.batch_size)
    self.prevTouch = events["ballTouch"].clone()
    self.apart = torch.where(events["ballTouch"], torch.zeros_like(self.apart), self.apart + dt)
    reward = sum(parts[k] for k in parts.keys())
    return reward, terms, parts
