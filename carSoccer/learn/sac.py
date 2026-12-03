import math, torch
from dataclasses import dataclass
from torch import Tensor
from carSoccer.models.sac import SACModel

@dataclass(frozen=True)
class SACConfig:
  lr: float = 3e-4                         # actor, critics and temperature
  gamma: float = 0.99                      # per decision (about 6 s at 17 Hz)
  tau: float = 0.005                       # target networks move this far toward the critics per update
  batchSize: int = 4096
  bufferSize: int = 300_000                # transitions kept (each car-decision is one)
  replayRatio: float = 4.0                 # transitions sampled per transition collected
  warmup: int = 50_000                     # transitions collected before the first update
  steps: int = 8                           # decisions per world per iteration
  targetEntropy: float = -2.0              # per action, -(action dims) as usual
  maxGradNorm: float = 10.0

class ReplayBuffer:
  """A ring of transitions as flat tensors. Observations are stored in float16 (half the memory; they are positions,
  speeds and angles, so three significant digits are plenty) and normalised only when sampled."""

  def __init__(self, size: int, actorSize: int, criticSize: int):
    self.size, self.next, self.full = size, 0, False
    half = dict(dtype=torch.float16)
    self.actor, self.nextActor = torch.zeros(size, actorSize, **half), torch.zeros(size, actorSize, **half)
    self.critic, self.nextCritic = torch.zeros(size, criticSize, **half), torch.zeros(size, criticSize, **half)
    self.action, self.reward = torch.zeros(size, 2), torch.zeros(size)
    self.terminal = torch.zeros(size, dtype=torch.bool)

  def __len__(self) -> int:
    return self.size if self.full else self.next

  def add(self, actor: Tensor, critic: Tensor, action: Tensor, reward: Tensor, terminal: Tensor,
          nextActor: Tensor, nextCritic: Tensor) -> None:
    n = actor.shape[0]
    idx = (self.next + torch.arange(n)) % self.size
    for dst, src in ((self.actor, actor), (self.critic, critic), (self.action, action), (self.reward, reward),
                     (self.terminal, terminal), (self.nextActor, nextActor), (self.nextCritic, nextCritic)):
      dst[idx] = src.to(dst.dtype)
    self.full = self.full or self.next + n >= self.size
    self.next = (self.next + n) % self.size

  def sample(self, n: int) -> dict[str, Tensor]:
    idx = torch.randint(len(self), (n,))
    return {"actor": self.actor[idx].float(), "critic": self.critic[idx].float(), "action": self.action[idx],
            "reward": self.reward[idx], "terminal": self.terminal[idx].float(),
            "nextActor": self.nextActor[idx].float(), "nextCritic": self.nextCritic[idx].float()}

class SAC:
  """Soft actor-critic updates (Haarnoja et al. 2018, with automatic temperature): clipped double-Q targets from the
  target networks, a reparameterised actor loss, and the temperature tuned toward targetEntropy."""

  def __init__(self, model: SACModel, cfg: SACConfig = SACConfig()):
    self.model, self.cfg = model, cfg
    self.actorOptimizer = torch.optim.Adam(model.actorParameters(), lr=cfg.lr)
    self.criticOptimizer = torch.optim.Adam(model.criticParameters(), lr=cfg.lr)
    self.alphaOptimizer = torch.optim.Adam([model.logAlpha], lr=cfg.lr)

  def update(self, b: dict[str, Tensor], rewardScale: float) -> dict[str, float]:
    """One gradient step on a sampled batch; rewards are divided by rewardScale (the running return std)."""
    m, c = self.model, self.cfg
    alpha = m.logAlpha.exp().detach()
    with torch.no_grad():
      nextAction, nextLogProb = m.sample(b["nextActor"])
      q1t, q2t = m.q(b["nextCritic"], nextAction, target=True)
      target = b["reward"] / rewardScale + c.gamma * (1 - b["terminal"]) * (torch.min(q1t, q2t) - alpha * nextLogProb)
    q1, q2 = m.q(b["critic"], b["action"])
    criticLoss = 0.5 * ((q1 - target) ** 2).mean() + 0.5 * ((q2 - target) ** 2).mean()
    self.step(self.criticOptimizer, criticLoss, m.criticParameters())

    action, logProb = m.sample(b["actor"])
    q1n, q2n = m.q(b["critic"], action)
    actorLoss = (alpha * logProb - torch.min(q1n, q2n)).mean()
    self.step(self.actorOptimizer, actorLoss, m.actorParameters())

    alphaLoss = -(m.logAlpha * (logProb.detach() + c.targetEntropy)).mean()
    self.step(self.alphaOptimizer, alphaLoss, [m.logAlpha])
    m.updateTargets(c.tau)
    return {"criticLoss": criticLoss.item(), "actorLoss": actorLoss.item(), "alpha": alpha.item(),
            "entropy": -logProb.mean().item(), "q": q1.mean().item()}

  def step(self, optimizer: torch.optim.Optimizer, loss: Tensor, params) -> None:
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(list(params), self.cfg.maxGradNorm)
    optimizer.step()

  def updatesFor(self, collected: int, bufferSize: int) -> int:
    """Gradient steps for this many new transitions, none until the buffer holds warmup of them."""
    if bufferSize < max(self.cfg.warmup, self.cfg.batchSize):
      return 0
    return max(1, math.ceil(collected * self.cfg.replayRatio / self.cfg.batchSize))
