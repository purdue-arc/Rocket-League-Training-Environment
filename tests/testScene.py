from dataclasses import replace

import mujoco, pytest, numpy as np, math

import carSoccer.config as cfg
from carSoccer.engine.sim.scene import ball, car
from carSoccer.engine.sim.scene.builder import buildScene

E_TOL = 0.05                             # allowed restitution error per pairing

@pytest.fixture(scope="module")
def scene():
  return buildScene(cfg.SceneConfig())

@pytest.fixture
def data(scene):
  return mujoco.MjData(scene.model)

# ---------- helpers ----------

def yaw(quat):
  w, x, y, z = quat
  return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

def place(scene, data, carIndex, pos, quat=(1, 0, 0, 0), vel=(0, 0, 0)):
  q, v = scene.layout.carQpos[carIndex], scene.layout.carQvel[carIndex]
  data.qpos[q:q + 3], data.qpos[q + 3:q + 7], data.qvel[v:v + 3] = pos, quat, vel

def placeBall(scene, data, pos, vel=(0, 0, 0), angvel=(0, 0, 0)):
  q, v = scene.layout.ballQpos, scene.layout.ballQvel
  data.qpos[q:q + 3], data.qvel[v:v + 3], data.qvel[v + 3:v + 6] = pos, vel, angvel

def ballVel(scene, data):
  v = scene.layout.ballQvel
  return data.qvel[v:v + 3].copy(), data.qvel[v + 3:v + 6].copy()

def carVel(scene, data, carIndex):
  v = scene.layout.carQvel[carIndex]
  return data.qvel[v:v + 3].copy()

def run(scene, data, seconds):
  for _ in range(round(seconds / scene.model.opt.timestep)):
    mujoco.mj_step(scene.model, data)

def zeroGravityModel(scene):
  model = scene.model.__copy__()
  model.opt.gravity[:] = 0
  return model

# ---------- structure ----------

def testSceneCompiles(scene):
  P = cfg.SceneConfig().carsPerTeam
  assert scene.model.nbody == 2 + 2 * P * 7          # world, ball, and per car: chassis, 2 knuckles, 4 wheels
  assert scene.model.nu == 2 * P * 6                  # 2 steering servos + 4 drive motors per car

def testLayoutShapes(scene):
  L, P = scene.layout, cfg.SceneConfig().carsPerTeam
  assert L.carQpos.shape == L.carQvel.shape == L.touchSensor.shape == (2 * P,)
  assert L.steerQpos.shape == L.steerAct.shape == (2 * P, 2)
  assert L.driveAct.shape == (2 * P, 4)
  assert len(L.carBodies) == 2 * P and all(len(b) == 7 for b in L.carBodies)

def testLayoutIndicesAreTheNamedObjects(scene):
  m, L = scene.model, scene.layout
  free = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "orange2")
  assert L.carQpos[5] == m.jnt_qposadr[free]
  assert m.actuator(int(L.driveAct[3, 2])).name == "orange0DriveRL"

@pytest.mark.parametrize("group", ["ballFloor", "ballWall", "ballCar", "carWall", "carCar"])
def testEachPairingHasItsOwnSolref(scene, group):
  contact = getattr(cfg.ContactsConfig(), group)
  expected = ball.contactSolref(max(contact.restitution, ball.E_MIN), cfg.SimConfig(), contact.duration)
  ids = scene.layout.pairIds[group]
  assert ids
  for i in ids:
    np.testing.assert_allclose(scene.model.pair_solref[i], expected, rtol=1e-5)
    assert scene.model.pair_dim[i] == contact.condim

def testBallFloorRollingFriction(scene):
  i = scene.layout.pairIds["ballFloor"][0]
  assert scene.model.pair_dim[i] == 6
  assert scene.model.pair_friction[i][3] == pytest.approx(cfg.ContactsConfig().ballFloor.rolling)

def testOnlyWheelsAndBallTouchAtRest(scene, data):
  run(scene, data, 0.5)
  P = cfg.SceneConfig().carsPerTeam
  assert data.ncon == 2 * P * 4 + 1                    # every wheel on the floor, plus the ball

# ---------- car probe ----------

def testProbeMatchesConfig():
  c = cfg.CarConfig()
  g = car.probeCar(c)
  assert (g.wheelbase, g.track, g.wheelRadius) == pytest.approx((c.wheelbase, c.track, c.wheelRadius), rel=1e-5)   # MJCF keeps 6 digits
  assert g.spawnHeight == pytest.approx(c.axleDrop + c.wheelRadius, rel=1e-5)
  assert g.steerSign == 1 and g.driveSign == 1

def testProbeCatchesRotatedSteerAxis():
  xml = car.carXML(cfg.CarConfig()).replace('axis="0 0 1"', 'axis="1 0 0"', 1)
  with pytest.raises(ValueError):
    car.probeCar(cfg.CarConfig(), xml)

def testProbeCatchesMirroredAxle():
  xml = car.carXML(cfg.CarConfig()).replace('axis="0 1 0"', 'axis="0 -1 0"', 1)
  with pytest.raises(ValueError):
    car.probeCar(cfg.CarConfig(), xml)

def testSteerLimitCoversInnerWheel():
  c = cfg.CarConfig()
  inner, outer = car.ackermannAngles(c.maxSteer, c.wheelbase, c.track)
  assert inner > c.maxSteer > outer
  assert car.steerLimit(c) == pytest.approx(inner + 0.05)

# ---------- driving ----------

def testCarRestsOnWheels(scene, data):
  run(scene, data, 1.0)
  q = scene.layout.carQpos[0]
  assert data.qpos[q + 2] == pytest.approx(scene.layout.geometry[0][0].spawnHeight, abs=0.005)

def testThrottleDrivesForward(scene, data):
  q = scene.layout.carQpos[0]
  x0, y0 = data.qpos[q], data.qpos[q + 1]
  data.ctrl[scene.layout.driveAct[0].numpy()] = 1.0
  run(scene, data, 1.0)
  assert data.qpos[q] - x0 > 0.5                      # blue0 faces +x
  assert abs(data.qpos[q + 1] - y0) < 0.05            # and drives straight

def testSteerLeftTurnsLeft(scene, data):
  q, L = scene.layout.carQpos[0], scene.layout
  data.ctrl[L.driveAct[0].numpy()] = 0.3
  data.ctrl[L.steerAct[0].numpy()] = car.ackermannAngles(0.4, L.geometry[0][0].wheelbase, L.geometry[0][0].track)
  run(scene, data, 1.0)
  assert yaw(data.qpos[q + 3:q + 7]) > 0.3

# ---------- bounce per pairing (zero gravity isolates the contact) ----------

def testBallFloorBounce(scene, data):
  placeBall(scene, data, (0, 0, cfg.BallConfig().radius + 0.001), vel=(0, 0, -8))
  run(scene, data, 0.05)
  assert ballVel(scene, data)[0][2] / 8 == pytest.approx(cfg.ContactsConfig().ballFloor.restitution, abs=E_TOL)

def testBallWallBounce(scene):
  data = mujoco.MjData(model := zeroGravityModel(scene))
  Y, r = cfg.ArenaConfig().width / 2, cfg.BallConfig().radius
  placeBall(scene, data, (0, Y - r - 0.001, cfg.ArenaConfig().wallHeight / 2), vel=(0, 8, 0))
  for _ in range(100):
    mujoco.mj_step(model, data)
  assert -ballVel(scene, data)[0][1] / 8 == pytest.approx(cfg.ContactsConfig().ballWall.restitution, abs=E_TOL)

def testBallCarBounce(scene):
  data = mujoco.MjData(model := zeroGravityModel(scene))
  c, r = cfg.CarConfig(), cfg.BallConfig().radius
  place(scene, data, 0, (-0.9, -0.7, 0.5))            # both float clear of the floor
  placeBall(scene, data, (-0.9, -0.7 - c.width / 2 - r - 0.001, 0.5), vel=(0, 6, 0))
  for _ in range(100):
    mujoco.mj_step(model, data)
  rel = ballVel(scene, data)[0][1] - carVel(scene, data, 0)[1]
  assert -rel / 6 == pytest.approx(cfg.ContactsConfig().ballCar.restitution, abs=E_TOL)

def testCarWallBounce(scene):
  data = mujoco.MjData(model := zeroGravityModel(scene))
  X, Y = cfg.ArenaConfig().length / 2, cfg.ArenaConfig().width / 2
  c, h = cfg.CarConfig(), scene.layout.geometry[0][0].spawnHeight
  place(scene, data, 2, (-X / 2, Y - c.width / 2 - 0.001, h + 0.02), vel=(0, 3, 0))
  for _ in range(100):
    mujoco.mj_step(model, data)
  assert -carVel(scene, data, 2)[1] / 3 == pytest.approx(cfg.ContactsConfig().carWall.restitution, abs=E_TOL)

def testCarCarBounce(scene):
  data = mujoco.MjData(model := zeroGravityModel(scene))
  c, h = cfg.CarConfig(), scene.layout.geometry[0][0].spawnHeight
  placeBall(scene, data, (0, 1.0, 1.0))
  place(scene, data, 1, (-c.length / 2 - 0.001, 0, h + 0.02), vel=(2, 0, 0))
  place(scene, data, 4, (c.length / 2 + 0.001, 0, h + 0.02), quat=(0, 0, 0, 1), vel=(-2, 0, 0))
  for _ in range(100):
    mujoco.mj_step(model, data)
  rel = carVel(scene, data, 4)[0] - carVel(scene, data, 1)[0]
  assert rel / 4 == pytest.approx(cfg.ContactsConfig().carCar.restitution, abs=E_TOL)

def testTouchSensorFiresOnBallCarContact(scene, data):
  c, r = cfg.CarConfig(), cfg.BallConfig().radius
  q = scene.layout.carQpos[0]
  x, y = data.qpos[q], data.qpos[q + 1]                # blue0 where the scene compiled it
  placeBall(scene, data, (x, y - c.width / 2 - r - 0.01, r), vel=(0, 4, 0))
  fired = np.zeros(6, dtype=bool)
  for _ in range(200):
    mujoco.mj_step(scene.model, data)
    fired |= data.sensordata[scene.layout.touchSensor.numpy()] > 0
  assert fired.tolist() == [True, False, False, False, False, False]

# ---------- spin ----------

def angledBounce(scene, data, spin=0.0):
  """Ball hits the floor at 45 degrees and 5 m/s per axis; returns (vx, wy) after the bounce."""
  r = cfg.BallConfig().radius
  placeBall(scene, data, (0, 0, r + 0.001), vel=(5, 0, -5), angvel=(0, spin, 0))
  run(scene, data, 0.03)
  v, w = ballVel(scene, data)
  return v[0], w[1]

def testAngledBounceSpinsForward(scene, data):
  vx, wy = angledBounce(scene, data)
  r, k = cfg.BallConfig().radius, 2 / 3                # hollow shell: I = k m r^2
  rolling = 5 / (1 + k)                                # perfect grip
  assert rolling - 0.01 < vx < 5                       # between perfect rolling and no friction
  assert 0 < wy * r < vx + 0.01                        # spins forward, at most rolling

def testBackspinCutsHorizontalSpeed(scene):
  vNone, _ = angledBounce(scene, mujoco.MjData(scene.model))
  vBack, _ = angledBounce(scene, mujoco.MjData(scene.model), spin=-40)
  assert vBack < vNone - 0.5

def testRollingBallSlows(scene, data):
  r = cfg.BallConfig().radius
  lane = cfg.ArenaConfig().width / (cfg.SceneConfig().carsPerTeam + 1) / 2   # halfway between parked cars
  placeBall(scene, data, (0, lane, r), vel=(1.5, 0, 0), angvel=(0, 1.5 / r, 0))
  run(scene, data, 1.0)
  assert 0.2 < ballVel(scene, data)[0][0] < 1.4

def testAngularMomentumConservedInFlight(scene, data):
  w0 = np.array([3.0, -7.0, 11.0])
  placeBall(scene, data, (0, 0, 1.5), angvel=w0)     # under the roof
  run(scene, data, 0.3)                                # still airborne
  np.testing.assert_allclose(ballVel(scene, data)[1], w0, rtol=1e-6)

def testChassisCentreOfMassIsLow(scene):
  """The chassis mass sits at comHeight above the floor, so hard turns slide the car instead of rolling it."""
  c, g = cfg.CarConfig(), scene.layout.geometry[0][0]
  chassis = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "blue0Chassis")
  assert scene.model.body_ipos[chassis][2] == pytest.approx(c.comHeight - g.spawnHeight)
  assert g.track / 2 / c.comHeight > cfg.ArenaConfig().floorFriction   # rollover needs more sideways grip than the tyres have

def testClosedArenaKeepsTheBallIn():
  """With roof=True and RL's ceiling, fired at RL's top ball speed in every direction, including at the wall above each
  goal, the ball never leaves the arena box: the walls reach the roof and the only openings are the goals."""
  a = replace(cfg.ArenaConfig(), roof=True, wallHeight=cfg.RL_CEILING * cfg.UU)
  sc = replace(cfg.SceneConfig(), arena=a)
  scene = buildScene(sc)
  data = mujoco.MjData(scene.model)
  X, Y, r = a.length / 2, a.width / 2, cfg.BallConfig().radius
  L = scene.layout
  speed = 6000 * cfg.UU                                 # RL's ball speed cap
  starts = [(0, 0, 1.0), (X - 1.0, 0, a.goalHeight + 0.4), (-X + 1.0, 0, a.goalHeight + 0.4), (X - 1.2, Y - 1.2, 1.5)]
  for start in starts:
    for k in range(12):
      th, up = 2 * math.pi * k / 12, 0.6 if k % 2 else -0.2
      vel = speed * np.array([math.cos(th), math.sin(th), up]) / math.hypot(1, up)
      mujoco.mj_resetData(scene.model, data)
      placeBall(scene, data, start, vel=vel)
      for _ in range(int(2.0 / scene.model.opt.timestep)):
        mujoco.mj_step(scene.model, data)
        x, y, z = data.qpos[L.ballQpos:L.ballQpos + 3]
        assert abs(x) < X + a.goalDepth + r and abs(y) < Y + r and z < a.wallHeight + r, (start, k, (x, y, z))

def testBallOverTheWallIsOut():
  """Open top, low walls: a ball lobbed over a side wall, or over an end wall beside the goal, counts as out; one
  rolling into the walls, or into the goal, does not."""
  import torch
  from carSoccer.engine.sim import rules
  a, m = cfg.ArenaConfig(), cfg.GameConfig().ballOutMargin
  assert not a.roof and a.wallHeight < a.goalHeight
  X, Y, G = a.length / 2, a.width / 2, a.goalWidth / 2
  pos = torch.tensor([[0, Y + m + 0.05, 0.1], [X + m + 0.05, G + 0.2, 0.1], [X + a.goalDepth + m + 0.05, 0, 0.1],
                      [0, Y - 0.1, 0.1], [X + 0.5, 0, 0.1], [X - 0.1, Y - 0.6, 0.3]])
  assert rules.ballOut(pos, a, m).tolist() == [True, True, True, False, False, False]

def testLobOverTheWallLeavesTheField(scene, data):
  """The walls are low enough to clear: a ball lobbed at a side wall lands outside it."""
  a = cfg.ArenaConfig()
  Y, L = a.width / 2, scene.layout
  placeBall(scene, data, (0, Y - 0.5, 0.2), vel=(0, 2.0, 3.0))
  for _ in range(int(1.5 / scene.model.opt.timestep)):
    mujoco.mj_step(scene.model, data)
  assert data.qpos[L.ballQpos + 1] > Y + 0.2
