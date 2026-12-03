import torch, carSoccer.config as cfg
from torch import Tensor
from carSoccer.engine import quat

def ballInGoal(ballPos: Tensor, arena: cfg.ArenaConfig, ballRadius: float) -> Tensor:
  """(N, 2) bool: [ball fully inside orange's goal at +x (blue scores), fully inside blue's goal at -x (orange scores)]."""
  x, y, z = ballPos.unbind(-1)
  mouth = (y.abs() < arena.goalWidth / 2) & (z < arena.goalHeight)
  line = arena.length / 2 + ballRadius
  return torch.stack([mouth & (x > line), mouth & (x < -line)], -1)

def latchGoals(inGoal: Tensor, latch: Tensor) -> tuple[Tensor, Tensor]:
  """A goal fires on the tick the ball first crosses the line, and not again until the latch is cleared at kickoff.
  Returns (goal (N, 2), new latch (N,))."""
  goal = inGoal & ~latch[:, None]
  return goal, latch | inGoal.any(-1)

def ballOut(ballPos: Tensor, arena: cfg.ArenaConfig, margin: float) -> Tensor:
  """(N,) bool: ball is more than margin past a side wall, past an end wall beside the goal mouth, behind a goal,
  or through the floor. With an open top this is how a ball cleared over a wall ends up."""
  x, y, z = ballPos.unbind(-1)
  X, Y = arena.length / 2, arena.width / 2
  besideGoal = (x.abs() > X + margin) & (y.abs() > arena.goalWidth / 2)
  return besideGoal | (x.abs() > X + arena.goalDepth + margin) | (y.abs() > Y + margin) | (z < -margin)

def flipped(carQuat: Tensor, threshold: float) -> Tensor:
  """(N, 2P) bool: car on its side or roof."""
  return quat.upZ(carQuat) < threshold
