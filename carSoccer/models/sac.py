import copy, math, torch
from dataclasses import dataclass
from tensordict import TensorDict
from torch import Tensor, nn
from carSoccer.components.obs.builders import ObsSpec
from carSoccer.models.encoders import actorSize, flattenObs, mlp, orthogonal
from carSoccer.models.normalizer import RunningNorm

@dataclass(frozen=True)
class SACSpec:
  hidden: tuple[int, ...] = (256, 256)     # actor layers
  criticHidden: tuple[int, ...] = (256, 256)   # each Q network's layers
  logStdRange: tuple[float, float] = (-5.0, 1.0)
  initAlpha: float = 0.1                   # starting entropy temperature
  throttleBias: float = 0.3                # initial throttle mean (before tanh), so early exploration moves the cars

class SACModel(nn.Module):
  """Soft actor-critic for one car, shared weights across slots: a tanh-squashed Gaussian actor on the agent's own
  observation, and twin Q networks (with slowly tracking target copies) on the privileged, noise-free `critic` entry
  plus this car's action. Same observation plumbing as AgentModel, so watching and evaluation work unchanged."""

  def __init__(self, obsSpec: ObsSpec, numSlots: int, spec: SACSpec = SACSpec()):
    super().__init__()
    self.spec, self.numSlots = spec, numSlots
    actorIn, criticIn = actorSize(obsSpec, numSlots), obsSpec.critic + numSlots
    self.actorNorm, self.criticNorm = RunningNorm(actorIn), RunningNorm(criticIn)
    self.actor = nn.Sequential(mlp(actorIn, spec.hidden), orthogonal(nn.Linear(spec.hidden[-1], 4), 0.01))   # mean 2, logStd 2
    with torch.no_grad():
      self.actor[-1].bias[0] = math.atanh(spec.throttleBias)
    q = lambda: nn.Sequential(mlp(criticIn + 2, spec.criticHidden), orthogonal(nn.Linear(spec.criticHidden[-1], 1), 1.0))
    self.q1, self.q2 = q(), q()
    self.q1Target, self.q2Target = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
    for p in [*self.q1Target.parameters(), *self.q2Target.parameters()]:
      p.requires_grad_(False)
    self.logAlpha = nn.Parameter(torch.tensor(math.log(spec.initAlpha)))

  def actorInput(self, obs: TensorDict) -> Tensor:
    return flattenObs(obs, self.numSlots)

  def criticInput(self, obs: TensorDict) -> Tensor:
    return flattenObs(obs, self.numSlots, keys=("critic",))

  def updateNormalizers(self, obs: TensorDict) -> None:
    self.actorNorm.update(self.actorInput(obs))
    self.criticNorm.update(self.criticInput(obs))

  def actorParameters(self):
    return self.actor.parameters()

  def criticParameters(self):
    return [*self.q1.parameters(), *self.q2.parameters()]

  def meanLogStd(self, actorFlat: Tensor) -> tuple[Tensor, Tensor]:
    mean, logStd = self.actor(self.actorNorm(actorFlat)).chunk(2, -1)
    return mean, logStd.clamp(*self.spec.logStdRange)

  def sample(self, actorFlat: Tensor) -> tuple[Tensor, Tensor]:
    """(action in [-1, 1] (B, 2), log probability of it (B,)), reparameterised so gradients flow through the action."""
    mean, logStd = self.meanLogStd(actorFlat)
    u = mean + logStd.exp() * torch.randn_like(mean)
    action = torch.tanh(u)
    logProb = torch.distributions.Normal(mean, logStd.exp()).log_prob(u).sum(-1)
    logProb = logProb - (2 * (math.log(2) - u - nn.functional.softplus(-2 * u))).sum(-1)   # tanh correction, stable form
    return action, logProb

  def q(self, criticFlat: Tensor, action: Tensor, target: bool = False) -> tuple[Tensor, Tensor]:
    x = torch.cat([self.criticNorm(criticFlat), action], -1)
    q1, q2 = (self.q1Target, self.q2Target) if target else (self.q1, self.q2)
    return q1(x).squeeze(-1), q2(x).squeeze(-1)

  @torch.no_grad()
  def updateTargets(self, tau: float) -> None:
    for net, target in ((self.q1, self.q1Target), (self.q2, self.q2Target)):
      for p, t in zip(net.parameters(), target.parameters()):
        t.lerp_(p, tau)

  @torch.no_grad()
  def act(self, obs: TensorDict, deterministic: bool = True) -> Tensor:
    """(B, 2) actions for playing, not training."""
    flat = self.actorInput(obs)
    if deterministic:
      return torch.tanh(self.meanLogStd(flat)[0])
    return self.sample(flat)[0]
