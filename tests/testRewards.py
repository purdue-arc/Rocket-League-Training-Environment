from dataclasses import replace
import pytest, torch

import carSoccer.config as cfg
from carSoccer.components.rewards import GameplayReward
from carSoccer.components.roster import Roster
from carSoccer.engine.base import emptyEvents, emptyGameState
from carSoccer.env import makeEnv

P = cfg.SceneConfig().carsPerTeam
W = cfg.RewardConfig()

@pytest.fixture(scope="module")
def env():
  env = makeEnv(2, nthread=0, observe=False)
  yield env
  env.close()

def events(N=2, touch=None, goal=None):
  ev = emptyEvents(N, P, torch.device("cpu"))
  if touch is not None:
    ev["ballTouch"] = torch.tensor(touch)
  if goal is not None:
    ev["goal"] = torch.tensor(goal)
  return ev

def moving(N=2, ballX=0.0, ballVel=(0.0, 0.0)):
  """State with every car driving at 1 m/s and the ball on the halfway line, so only the term under test pays."""
  state = emptyGameState(N, P, torch.device("cpu"))
  state["car", "vel"][..., 0] = 1.0
  state["ball", "pos"][:, 0] = ballX
  state["ball", "vel"][:, :2] = torch.tensor(ballVel)
  return state

def reward(env, N=1):
  return GameplayReward(N, env.ctx, DECISION, W)

DECISION = cfg.GameConfig().actionRepeat / cfg.GameConfig().controlHz   # s per decision

# ---------- reward terms ----------

def testPartsSumToReward(env):
  r, terms, parts = reward(env, 2)(events(goal=[[True, False], [False, False]], touch=[[True] + [False] * 5] * 2), moving(2, ballX=1.0))
  torch.testing.assert_close(r, sum(parts[k] for k in parts.keys()))

def testEveryNewTouchPaysEvenAwayFromGoal(env):
  away = moving(1, ballVel=(-3.0, 0.0))                               # blue0 knocks the ball back toward its own goal
  r, terms, parts = reward(env)(events(1, touch=[[True] + [False] * 5]), away)
  assert parts["touch"][0, 0] == W.touch

def testOnlyNewTouchesPay(env):
  fn = reward(env)
  holding = events(1, touch=[[True, False, False, False, False, False]])
  assert fn(holding, moving(1))[1]["newTouch"][0, 0] == 1
  assert fn(holding, moving(1))[1]["newTouch"][0, 0] == 0             # still parked on the ball: nothing
  for _ in range(round(W.touchCooldown / DECISION) + 1):
    fn(events(1), moving(1))
  assert fn(holding, moving(1))[1]["newTouch"][0, 0] == 1             # let go for the cooldown and touched again

def testTouchCooldownStopsJitterFarming(env):
  fn, state = reward(env), moving(1)
  touch, apart = events(1, touch=[[True] + [False] * 5]), events(1)
  assert fn(touch, state)[1]["newTouch"][0, 0] == 1
  fn(apart, state)                                                      # let go for one decision
  assert fn(touch, state)[1]["newTouch"][0, 0] == 0                    # bumped it again 0.06 s later: not new
  for _ in range(round(W.touchCooldown / DECISION) + 1):               # backed off for the cooldown
    fn(apart, state)
  assert fn(touch, state)[1]["newTouch"][0, 0] == 1

def testKickoffForgetsTouches(env):
  fn = reward(env)
  holding = events(1, touch=[[True] + [False] * 5])
  fn(holding, moving(1))
  fn.reset(torch.tensor([True]))
  assert fn(holding, moving(1))[1]["newTouch"][0, 0] == 1

def testGoalPaysWholeTeamAndCostsTheOther(env):
  parts = reward(env, 2)(events(goal=[[True, False], [False, True]]), moving())[2]
  assert parts["goal"][0].tolist() == [W.goal] * P + [-W.goal] * P                 # blue scored in world 0
  assert parts["goal"][1].tolist() == [-W.goal] * P + [W.goal] * P                 # orange scored in world 1

def testZeroSumPartsCancelInEveryWorld(env):
  weights = replace(W, zeroSum=("goal", "touch", "still", "retreat"))
  fn = GameplayReward(2, env.ctx, DECISION, weights)
  state = moving(2)
  state["car", "vel"][0, :, 0] = torch.linspace(0, 2, 2 * P)            # different speeds and positions per car
  state["car", "pos"][..., 0] = torch.linspace(-3, 3, 2 * P)
  r, _, parts = fn(events(touch=[[True] + [False] * (2 * P - 1)] * 2, goal=[[True, False], [False, False]]), state)
  for k in parts.keys():
    torch.testing.assert_close(parts[k].sum(-1), torch.zeros(2), atol=1e-5, rtol=0)
  torch.testing.assert_close(r.sum(-1), torch.zeros(2), atol=1e-5, rtol=0)

def testPerAgentTermsStayPerAgent(env):
  parts = reward(env)(events(1, touch=[[True] + [False] * (2 * P - 1)]), moving(1))[2]
  assert parts["touch"][0].tolist() == [W.touch] + [0] * (2 * P - 1)    # nobody else pays for blue0's touch
  oneSided = GameplayReward(1, env.ctx, DECISION, replace(W, zeroSum=()))
  goal = oneSided(events(1, goal=[[True, False]]), moving(1))[2]["goal"][0]
  assert goal.tolist() == [W.goal] * P + [0] * P                        # goal per agent: the scorers only

def testZeroSumRejectsUnknownTerms(env):
  with pytest.raises(ValueError):
    GameplayReward(1, env.ctx, DECISION, replace(W, zeroSum=("possession",)))

def testStillPenaltyIsInverseSpeed(env):
  state = moving(1)
  state["car", "vel"][0, :3, 0] = torch.tensor([2.0, 0.5, 0.0])       # blue cars at 2, 0.5 and 0 m/s
  parts = reward(env)(events(1), state)[2]
  expected = [-W.still * DECISION / v for v in (2.0, 0.5, W.stillMinSpeed)]
  assert parts["still"][0, :3].tolist() == pytest.approx(expected)    # parked is capped at 1 / stillMinSpeed

def testRetreatCostsOnlyDrivingAwayFromTheBall(env):
  state = moving(1)                                                     # ball at the origin, every car at 1 m/s in +x
  state["car", "pos"][0, :3, :2] = torch.tensor([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.0]])   # toward, away, sideways
  parts = reward(env)(events(1), state)[2]
  assert parts["retreat"][0, :3].tolist() == pytest.approx([0, -W.retreat * DECISION, 0], abs=1e-6)

def testCirclingLosesToRetreat(env):
  fn, state, total = reward(env), moving(1), 0.0
  for k in range(40):                                                   # a loop of radius 1 around (-3, 0), 1 m/s
    a = 2 * torch.pi * k / 40
    state["car", "pos"][0, 0, :2] = torch.tensor([-3.0 + torch.cos(torch.tensor(a)).item(), torch.sin(torch.tensor(a)).item()])
    state["car", "vel"][0, 0, :2] = torch.tensor([-torch.sin(torch.tensor(a)).item(), torch.cos(torch.tensor(a)).item()])
    total += fn(events(1), state)[2]["retreat"][0, 0].item()
  assert total < 0

def testGoalOutweighsTheSmallTermsOverAMatch():
  """Over a 60 s match: a new touch every cooldown is worth under two goals, and parking the whole match costs under
  four, so goals stay the big events while touching and moving still matter."""
  seconds = cfg.GameConfig().matchSeconds
  assert seconds / W.touchCooldown * W.touch < 2 * W.goal
  assert seconds * W.still / W.stillMinSpeed < 4 * W.goal
def testEnvRewardsAGoal(env):
  env.reset()
  X, r = cfg.ArenaConfig().length / 2, cfg.BallConfig().radius
  target = env.state.clone()
  target["ball", "pos"][:] = torch.tensor([X + r + 0.05, 0, r])        # in orange's goal: blue scores
  env.engine.setState(torch.ones(2, dtype=torch.bool), target)
  _, r, ev = env.step(torch.zeros(2, 2 * P, 2))
  assert ev["goal"][:, 0].all()
  assert (r[:, :P] > 0).all() and (r[:, P:] < 0).all()
  assert (ev["rewardParts", "goal"][:, :P] == W.goal).all() and (ev["rewardParts", "goal"][:, P:] == -W.goal).all()

def testEnvRewardsTouchesInPlay(env):
  env.reset()
  push = torch.zeros(2, 2 * P, 2)
  push[:, 0, 0] = 1.0                                                  # blue0 drives straight at the ball from kickoff
  touches = torch.zeros(2, 2 * P)
  for _ in range(100):                                                 # 6 s: the diagonal kickoff spot is 3.5 m out
    _, _, ev = env.step(push)
    touches += ev["rewardTerms", "newTouch"]
  assert (touches[:, 0] >= 1).all() and touches[:, 1:P].sum() == 0     # idle teammates earn nothing

# ---------- roster ----------

def testRosterSlicesAndCombine():
  roster = Roster(8, P, [(0.75, "learner", "learner"), (0.25, "learner", "scripted")], torch.device("cpu"))
  assert roster.cars("learner").sum() == 6 * 6 + 2 * 3
  assert roster.cars("scripted")[6:, P:].all() and not roster.cars("scripted")[:6].any()
  actions = roster.combine({"learner": torch.ones(8, 2 * P, 2), "scripted": -torch.ones(8, 2 * P, 2)})
  assert actions[7, :P].eq(1).all() and actions[7, P:].eq(-1).all() and actions[0].eq(1).all()
