import math, torch, carSoccer.config as cfg
from tensordict import TensorDict
from torch import Tensor
from carSoccer.components.ctx import Ctx
from carSoccer.engine import quat
from carSoccer.engine.base import GameState, maskedAssign
from carSoccer.engine.sim.simEngine import nominalParams

class StateMutator:
  """Writes the next start state, in place, for worlds where mask is True."""
  on = "kickoff"                           # "kickoff": every kickoff, including match start; "match": match start only
  setsParams = False                       # True if it writes state.params, which the engine then applies to the model

  def apply(self, state: GameState, mask: Tensor, ctx: Ctx) -> None:
    raise NotImplementedError

def standardFormation(ctx: Ctx) -> tuple[Tensor, Tensor]:
  """RL's kickoff spots, (2P, 2) positions and (2P,) headings, every car facing the ball. Blue takes the first P of
  cfg.RL_KICKOFFS (diagonals first, then far back centre, then back left and right) scaled to the arena; orange is
  blue rotated 180 degrees, so both teams see the same kickoff in their own frame."""
  P = ctx.carsPerTeam
  if not 1 <= P <= len(cfg.RL_KICKOFFS):
    raise ValueError(f"{P} cars per team: RL has kickoff spots for 1 to {len(cfg.RL_KICKOFFS)}")
  scale = ctx.arena.length / cfg.RL_FIELD_LENGTH                         # m per uu of this arena
  spots = cfg.RL_KICKOFFS[:P] if P > 1 else cfg.RL_KICKOFFS[2:3]        # 1v1: far back centre, straight at the ball
  blue = torch.tensor(spots, device=ctx.device) * scale
  pos = torch.cat([blue, -blue])
  yaw = torch.atan2(-pos[:, 1], -pos[:, 0])                              # facing the centre spot
  return pos, yaw

def scatteredStarts(ctx: Ctx, numWorlds: int) -> tuple[Tensor, Tensor, Tensor]:
  """Random car positions (N, 2P, 2), headings (N, 2P) and ball position (N, 3). Every object takes its own cell of a
  coarse grid, jittered, so nothing starts overlapping."""
  C = 2 * ctx.carsPerTeam
  cell = ctx.arena.width * 0.9 / 5                              # m: 5 cells across and about 6 along, 30 for up to 11 objects
  jitter = cell * 0.15                                          # cells stay 0.7 cell apart, several car lengths
  nx, ny = int(ctx.arena.length * 0.9 // cell), int(ctx.arena.width * 0.9 // cell)
  gx = (torch.arange(nx, device=ctx.device) - (nx - 1) / 2) * cell
  gy = (torch.arange(ny, device=ctx.device) - (ny - 1) / 2) * cell
  centres = torch.stack(torch.meshgrid(gx, gy, indexing="ij"), -1).view(-1, 2)            # (cells, 2)
  pick = ctx.rand(numWorlds, centres.shape[0]).argsort(-1)[:, :C + 1]                      # (N, 2P + 1)
  xy = centres[pick] + ctx.randUniform((numWorlds, C + 1, 2), -jitter, jitter)
  ballPos = torch.cat([xy[:, C], torch.full((numWorlds, 1), ctx.ballRadius, device=ctx.device)], -1)
  return xy[:, :C], ctx.randUniform((numWorlds, C), -math.pi, math.pi), ballPos

class Kickoff(StateMutator):
  """Standard formation, or with probability scatterProb a scattered start (random kickoffs, guide Section 3).
  Scattered starts begin mid-play: cars already driving along their heading, the ball rolling, and with probability
  airProb the ball in the air."""

  def __init__(self, scatterProb: float = 0.0, carSpeed: float = 1.5, ballSpeed: float = 3.0, airProb: float = 0.2,
               airHeight: float = 1.0):
    self.scatterProb, self.carSpeed, self.ballSpeed, self.airProb = scatterProb, carSpeed, ballSpeed, airProb   # m/s
    self.airHeight = airHeight                                             # m, highest a scattered ball starts

  def apply(self, state: GameState, mask: Tensor, ctx: Ctx) -> None:
    N, C = mask.shape[0], 2 * ctx.carsPerTeam
    pos, yaw = standardFormation(ctx)
    pos, yaw = pos.expand(N, C, 2), yaw.expand(N, C)
    ballPos = torch.tensor([0.0, 0.0, ctx.ballRadius], device=ctx.device).expand(N, 3)
    scatter = ctx.rand(N) < self.scatterProb
    sPos, sYaw, sBall = scatteredStarts(ctx, N)
    pos = torch.where(scatter[:, None, None], sPos, pos)
    yaw = torch.where(scatter[:, None], sYaw, yaw)
    ballPos = torch.where(scatter[:, None], sBall, ballPos)
    height = ctx.spawnHeights[state["params", "variant"]]                  # each car's own body, (N, 2P)
    pos = torch.cat([pos, height[..., None]], -1)

    carVel, ballPos, ballVel = self.motion(ctx, scatter, yaw, ballPos)
    car = TensorDict({
      "pos": pos, "quat": quat.fromYaw(yaw), "vel": carVel, "angvel": torch.zeros(N, C, 3, device=ctx.device),
      "steer": torch.zeros(N, C, device=ctx.device), "uprightTime": torch.zeros(N, C, device=ctx.device),
      "sinceTouch": torch.zeros(N, C, device=ctx.device),                   # every kickoff restarts each car's clock
    }, batch_size=[N])
    ball = TensorDict({"pos": ballPos, "vel": ballVel, "angvel": torch.zeros(N, 3, device=ctx.device)}, batch_size=[N])
    maskedAssign(state["car"], car, mask)
    maskedAssign(state["ball"], ball, mask)

  def motion(self, ctx: Ctx, scatter: Tensor, yaw: Tensor, ballPos: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Velocities for scattered worlds (standard kickoffs stay at rest): car (N, 2P, 3), ball position and velocity (N, 3)."""
    N, C = yaw.shape
    speed = ctx.randUniform((N, C), -self.carSpeed / 3, self.carSpeed)    # mostly forward, sometimes reversing
    carVel = torch.stack([speed * yaw.cos(), speed * yaw.sin(), torch.zeros_like(speed)], -1)
    heading = ctx.randUniform((N,), -math.pi, math.pi)
    rolling = ctx.randUniform((N,), 0.0, self.ballSpeed)
    air = ctx.rand(N) < self.airProb
    height = torch.where(air, ctx.randUniform((N,), ctx.ballRadius + 0.1, self.airHeight), ballPos[:, 2])
    vz = torch.where(air, ctx.randUniform((N,), -1.0, 3.0), torch.zeros(N, device=ctx.device))
    ballVel = torch.stack([rolling * heading.cos(), rolling * heading.sin(), vz], -1)
    s = scatter[:, None]
    return (torch.where(s[..., None], carVel, torch.zeros_like(carVel)),
            torch.where(s, torch.cat([ballPos[:, :2], height[:, None]], -1), ballPos),
            torch.where(s, ballVel, torch.zeros_like(ballVel)))

class NewMatch(StateMutator):
  """Score and match clock back to zero."""
  on = "match"

  def apply(self, state: GameState, mask: Tensor, ctx: Ctx) -> None:
    state["score"] = torch.where(mask[:, None], torch.zeros_like(state["score"]), state["score"])
    state["clock"] = torch.where(mask, torch.zeros_like(state["clock"]), state["clock"])

class SampleCarVariant(StateMutator):
  """Each match drives a car variant drawn uniformly from the scene's variants (car-model invariance)."""
  on, setsParams = "match", True

  def apply(self, state: GameState, mask: Tensor, ctx: Ctx) -> None:
    variant = (ctx.rand(mask.shape[0]) * ctx.numVariants).long().clamp(max=ctx.numVariants - 1)
    state["params", "variant"] = torch.where(mask, variant, state["params", "variant"])

class RandomPhysics(StateMutator):
  """Per-match physics randomisation: floor friction, ball mass, each pairing's restitution and friction, each car's
  motor strength and steering trim, and command latency."""
  on, setsParams = "match", True

  def __init__(self, sceneCfg: cfg.SceneConfig, ranges: cfg.RandomizationConfig = cfg.RandomizationConfig()):
    self.nominal, self.ranges = nominalParams(sceneCfg), ranges

  def apply(self, state: GameState, mask: Tensor, ctx: Ctx) -> None:
    r, nominal, N, C = self.ranges, self.nominal, mask.shape[0], 2 * ctx.carsPerTeam
    restitution = torch.tensor(nominal["restitution"], device=ctx.device)
    friction = torch.tensor(nominal["contactFriction"], device=ctx.device)
    lo, hi = r.latencyTicks
    drawn = {
      "floorFriction": nominal["floorFriction"] * ctx.randUniform((N,), *r.floorFriction),
      "ballMass": nominal["ballMass"] * ctx.randUniform((N,), *r.ballMass),
      "restitution": restitution + ctx.randUniform((N, restitution.shape[0]), -r.restitution, r.restitution),
      "contactFriction": friction * ctx.randUniform((N, friction.shape[0]), *r.contactFriction),
      "motorStrength": ctx.randUniform((N, C), *r.motorStrength),
      "steerTrim": ctx.randUniform((N, C), -r.steerTrim, r.steerTrim),
      "latency": lo + (ctx.rand(N) * (hi - lo + 1)).long().clamp(max=hi - lo),
    }
    params = state["params"]
    for key, value in drawn.items():
      old = params[key]
      params[key] = torch.where(mask.view(-1, *[1] * (old.dim() - 1)), value.to(old.dtype), old)
