from dataclasses import dataclass, fields, is_dataclass, replace

INCH = 0.0254                              # inch -> meter
FOOT = 12 * INCH                           # foot -> meter
MPH = 0.44704                              # mile per hour -> m/s

# ---------- Rocket League proportions ----------
# Rocket League in Unreal units (uu; 1 uu = 1 cm in game), from the RLBot wiki "Useful Game Values" and the RLGym
# game values cheatsheet; the Octane hitbox is the commonly cited community figure. Every size below is one of these
# times UU, so the whole scene keeps RL's proportions (see notes/rocketLeaguePlan.md).
RL_FIELD_LENGTH = 10240.0                  # back wall to back wall (y = +-5120 in game)
RL_FIELD_WIDTH = 8192.0                    # side wall to side wall (x = +-4096)
RL_CEILING = 2044.0
RL_CORNER = 1152.0                         # leg of the 45 degree corner cut (corner planes meet the axes at +-8064)
RL_GOAL_WIDTH = 2 * 892.755
RL_GOAL_HEIGHT = 642.775
RL_GOAL_DEPTH = 880.0
RL_BALL_RADIUS = 91.25                     # RLGym; the older RLBot figure is 92.75
RL_CAR_LENGTH, RL_CAR_WIDTH, RL_CAR_HEIGHT = 118.01, 84.20, 36.16   # Octane hitbox
RL_WHEEL_RADIUS = 14.0                     # Octane wheels are 12.5 (front) and 15 (rear)
RL_WHEELBASE, RL_TRACK = 85.0, 52.0
RL_TOP_SPEED = 1410.0                      # uu/s, full throttle without boost (2300 with boost; ours have none)
RL_THROTTLE_ACCEL = 1600.0                 # uu/s^2 from rest, falling to 0 at top speed
RL_CAR_BALL_MASS = 180.0 / 30.0            # car mass : ball mass
RL_KICKOFFS = ((-2560.0, -2048.0), (-2560.0, 2048.0), (-4608.0, 0.0), (-3840.0, -256.0), (-3840.0, 256.0))
# blue kickoff spots in sim axes (x goal to goal, blue defends -x): two diagonals, far back centre, back left and right

UU = 36 * 12 * 0.0254 / RL_FIELD_LENGTH   # m per uu: RL's field fits the 36 ft (10.97 m) field trained on so far
FIELD_SCALE = 0.4                          # the arena's floor plan (length, width, corners) at 0.4 of RL's,
                                           # cars, ball and speeds at full RL scale
GOAL_SCALE = 0.8                           # goals keep RL's shape at 0.8 of its size

@dataclass(frozen=True)
class BallConfig:
  radius: float = RL_BALL_RADIUS * UU      # m, 0.098: wider than a car, as in RL
  mass: float = 0.3 / RL_CAR_BALL_MASS     # kg, 0.05 (a foam ball): RL's 1 : 6 against the 0.3 kg car
  restitutionFloor: float = 0.6            # dimensionless, RL's 60%

@dataclass(frozen=True)
class SimConfig:
  timestep: float = 0.001                  # s
  contactDuration: float = 0.010          # s, assumed; measure on the real ball later
  minContactSteps: int = 10              # contact must last at least this many timesteps

@dataclass(frozen=True)
class ContactConfig:
  restitution: float                       # dimensionless, assumed until measured
  duration: float = 0.010                  # s, assumed
  friction: float = 1.0                    # sliding coefficient, assumed
  torsional: float = 0.005                 # m, spin friction; used when condim = 6, assumed
  rolling: float = 0.0                     # m, rolling friction; used when condim = 6
  condim: int = 3                          # 3 sliding, 6 adds rolling resistance

@dataclass(frozen=True)
class ContactsConfig:
  ballFloor: ContactConfig = ContactConfig(restitution=0.6, condim=6, friction=1.5, rolling=0.01)    # RL's 60% bounce; rolling scaled to the smaller ball
  ballWall: ContactConfig = ContactConfig(restitution=0.6)                             # assumed
  ballCar: ContactConfig = ContactConfig(restitution=0.5)                              # assumed
  carWall: ContactConfig = ContactConfig(restitution=0.3, friction=0.5)                # assumed; also chassis-floor
  carCar: ContactConfig = ContactConfig(restitution=0.3, friction=0.5)                 # assumed

@dataclass(frozen=True)
class ArenaConfig:
  """RL's floor plan (FIELD_SCALE of it at the scene scale) inside low walls with an open top: a ball that clears a
  wall is out (a kickoff), so it can only stay in play on the field or in a goal. Goal height and depth are RL's.
  roof=True with wallHeight=RL_CEILING * UU gives RL's closed box."""
  length: float = RL_FIELD_LENGTH * UU * FIELD_SCALE   # m, along x, back wall to back wall: 4.39
  width: float = RL_FIELD_WIDTH * UU * FIELD_SCALE     # m, along y: 3.51
  wallHeight: float = RL_CEILING * UU / 5  # m, 0.44: a fifth of RL's ceiling, over twice the ball's diameter
  roof: bool = False                       # True closes the top at wallHeight
  wallThickness: float = 0.10              # m, collider thickness outside the field
  chamfer: float = RL_CORNER * UU * FIELD_SCALE         # m, leg length of the 45 degree corner pieces: 0.49
  goalWidth: float = RL_GOAL_WIDTH * UU * GOAL_SCALE     # m, 1.53: RL's goal shape (1785 x 643 x 880 uu)
  goalHeight: float = RL_GOAL_HEIGHT * UU * GOAL_SCALE   # m, 0.55
  goalDepth: float = RL_GOAL_DEPTH * UU * GOAL_SCALE     # m, 0.75
  floorFriction: float = 1.5               # sliding coefficient for wheels on the floor, assumed; rollover needs track/2/comHeight = 2

@dataclass(frozen=True)
class CarConfig:
  """An RL Octane at scale UU: about 12.6 x 9.0 x 3.9 cm, narrower than the ball."""
  length: float = RL_CAR_LENGTH * UU       # m, chassis collider
  width: float = RL_CAR_WIDTH * UU         # m, chassis collider
  height: float = RL_CAR_HEIGHT * UU       # m, chassis collider
  mass: float = 0.3                        # kg, whole car (a small RC car), assumed
  wheelMass: float = 0.01                  # kg per wheel, assumed
  knuckleMass: float = 0.005               # kg per steering knuckle, assumed
  wheelRadius: float = RL_WHEEL_RADIUS * UU   # m
  wheelbase: float = RL_WHEELBASE * UU     # m, front to rear axle
  track: float = RL_TRACK * UU             # m, left to right wheel centres
  axleDrop: float = 13.0 * UU              # m, wheel centres below the chassis centre (about 1 cm of ground clearance)
  comHeight: float = 13.0 * UU             # m, chassis centre of mass above the floor, low so the car slides before it rolls
  maxSteer: float = 0.50                   # rad, centre steer angle at full lock, assumed
  topSpeed: float = RL_TOP_SPEED * UU      # m/s, 1.51: RL full throttle without boost
  stallTorque: float = 0.3 * RL_THROTTLE_ACCEL * UU * RL_WHEEL_RADIUS * UU / 4   # N m per wheel: RL's acceleration from rest
  steerKp: float = 10.0                    # N m / rad, steering servo stiffness, assumed
  steerDamping: float = 0.3                # N m s / rad, steering joint damping, assumed
  steerArmature: float = 0.001             # kg m^2, steering joint armature, assumed
  wheelDamping: float = 1e-6               # N m s / rad, wheel bearing damping: about 5% of the stall torque at top speed

@dataclass(frozen=True)
class VariantConfig:
  count: int = 32                          # variants compiled at startup, each a different random car in every slot; variant 0 is all nominal
  sizeScale: tuple[float, float] = (0.85, 1.15)      # dimensionless, scales chassis, wheelbase, track and axle drop, assumed
  wheelScale: tuple[float, float] = (0.85, 1.15)     # dimensionless, wheel radius, clamped to stay under the chassis, assumed
  massScale: tuple[float, float] = (0.7, 1.3)        # dimensionless, whole car, assumed
  motorScale: tuple[float, float] = (0.7, 1.3)       # dimensionless, stall torque, assumed
  seed: int = 0                            # variants are drawn once from this seed, so a run is reproducible

@dataclass(frozen=True)
class SceneConfig:
  ball: BallConfig = BallConfig()
  sim: SimConfig = SimConfig()
  arena: ArenaConfig = ArenaConfig()
  car: CarConfig = CarConfig()
  contacts: ContactsConfig = ContactsConfig()
  variants: VariantConfig = VariantConfig()
  carsPerTeam: int = 3                     # P, cars per team: 1 to 5

@dataclass(frozen=True)
class SensorConfig:
  """Tracking-system failure modes applied to the true state to make state.measured. All zero is a perfect sensor."""
  carPosNoise: float = 0.0                 # m, std of car position noise
  ballPosNoise: float = 0.0                # m, std of ball position noise
  carVelNoise: float = 0.0                 # m/s, std of car velocity noise
  ballVelNoise: float = 0.0                # m/s, std of ball velocity noise
  angvelNoise: float = 0.0                 # rad/s, std of angular velocity noise
  yawNoise: float = 0.0                    # rad, std of car heading noise
  dropStart: float = 0.0                   # per tick, chance a tracked object starts a dropout (holds its last value)
  dropEnd: float = 1.0                     # per tick, chance a dropout ends; bursts last about 1 / dropEnd ticks
  ballDropScale: float = 1.0               # ball starts dropouts this many times as often as a car
  spikeProb: float = 0.0                   # per tick per object, chance of a position spike
  spikeSize: float = 0.0                   # m, std of a spike
  lagTicks: int = 0                        # control ticks the measurement trails the truth
  lagJitterProb: float = 0.0               # per tick, chance a measurement arrives one tick later still
  maxLagTicks: int = 3                     # control ticks of history kept

  def isPerfect(self) -> bool:
    return self == SensorConfig()

  @classmethod
  def realistic(cls) -> "SensorConfig":
    """An overhead camera at 50 Hz, all assumed until fitted from real logs (guide Section 15)."""
    return cls(carPosNoise=0.01, ballPosNoise=0.02, carVelNoise=0.05, ballVelNoise=0.1, angvelNoise=0.1, yawNoise=0.02,
               dropStart=0.01, dropEnd=0.3, ballDropScale=2.0, spikeProb=0.002, spikeSize=0.3,
               lagTicks=1, lagJitterProb=0.1)

@dataclass(frozen=True)
class RandomizationConfig:
  """Per-match physics randomisation ranges; each value is drawn uniformly at match start."""
  floorFriction: tuple[float, float] = (0.7, 1.2)    # scale on ArenaConfig.floorFriction, assumed
  ballMass: tuple[float, float] = (0.85, 1.15)       # scale on BallConfig.mass, assumed
  restitution: float = 0.05                          # dimensionless, +- on every pairing's restitution
  contactFriction: tuple[float, float] = (0.8, 1.2)  # scale on every pairing's sliding friction, assumed
  motorStrength: tuple[float, float] = (0.85, 1.15)  # scale on each car's stall torque, assumed
  steerTrim: float = 0.03                            # rad, +- per-car steering offset, assumed
  latencyTicks: tuple[int, int] = (0, 2)             # control ticks, inclusive, assumed until radio round-trips are measured

@dataclass(frozen=True)
class RewardConfig:
  """Per car. Event terms are paid once per event; rate terms are per second, so they mean the same at any decision rate.
  Every term is either per agent (what this car did) or zero-sum (listed in zeroSum): then each car is paid its own
  value minus the opposing team's mean, so in every world the zero-sum parts of all cars add up to exactly 0."""
  goal: float = 100.0                      # to every car of the scoring team; zero-sum, so the conceding team gets -100
  touch: float = 3.0                       # per new touch, whatever direction the ball goes
  touchCooldown: float = 1.0               # s a car must go without touching the ball before a touch is new again: no farming by jittering against it
  still: float = 0.1                       # per second, times 1 / speed; a nudge only: a big one taught driving in circles
  stillMinSpeed: float = 0.2               # m/s, speed floor in the still term: parked costs still / 0.2 = 0.5 per second
  retreat: float = 3.0                     # per second, per m/s a car drives away from the ball; driving toward it pays nothing, so loops cost
  zeroSum: tuple[str, ...] = ("goal",)     # terms paid as mine minus the opponents' mean; the rest are per agent (goal, touch, still, retreat)

@dataclass(frozen=True)
class GameConfig:
  controlHz: float = 50.0                  # Hz, control ticks per second, assumed
  actionRepeat: int = 3                    # control ticks per decision
  matchSeconds: float = 60.0               # s
  latencyTicks: int = 0                    # control ticks of command delay, assumed until measured
  maxLatencyTicks: int = 3                 # control ticks, size of the latency ring buffer
  throttleDeadband: float = 0.05           # |u| below this produces no torque, assumed
  motorTau: float = 0.05                   # s, first-order motor lag, assumed
  steerRate: float = 6.0                   # rad/s, servo slew limit, assumed
  airDensity: float = 1.2                  # kg/m^3
  ballDrag: float = 0.47                   # drag coefficient of a sphere, assumed
  ballLift: float = 0.5                    # Magnus coefficient, assumed
  flippedUp: float = 0.3                   # car counts as flipped when its up axis z component is below this
  flipRecoverSeconds: float = 1.0          # s flipped before the car is set upright
  ballOutMargin: float = 0.2               # m past a wall's inner face before the ball counts as out (wall 0.1 + ball radius)
  ballStallSeconds: float = 0.0            # s the ball may sit below ballStallSpeed before a kickoff; 0 = never (each kickoff hands out approach reward)
  ballStallSpeed: float = 0.1              # m/s
  sensors: SensorConfig = SensorConfig()  # perfect by default; SensorConfig.realistic() for training


# ---------- overrides from the command line ----------

def parseLike(text: str, like):
  """Parse text to the type of an existing config value."""
  if isinstance(like, bool):
    return text.lower() in ("1", "true", "yes", "on")
  if isinstance(like, int):
    return int(text)
  if isinstance(like, float):
    return float(text)
  if isinstance(like, tuple):
    if text.strip().lower() in ("", "none"):
      return ()
    return tuple(type(like[0])(v) if like else v.strip() for v in text.split(","))
  return text

def override(obj, path: str, text: str):
  """Copy of a frozen config with one dotted field (e.g. "car.length") replaced; the value takes that field's type."""
  head, _, rest = path.partition(".")
  names = [f.name for f in fields(obj)]
  if head not in names:
    raise KeyError(f"{type(obj).__name__} has no field {head!r}; choose from {names}")
  current = getattr(obj, head)
  if rest:
    if not is_dataclass(current):
      raise KeyError(f"{type(obj).__name__}.{head} is a value, not a section")
    return replace(obj, **{head: override(current, rest, text)})
  if is_dataclass(current):
    raise KeyError(f"{type(obj).__name__}.{head} is a section; set one of its fields, e.g. {head}.{fields(current)[0].name}")
  return replace(obj, **{head: parseLike(text, current)})

def applySettings(settings, scene: SceneConfig = SceneConfig(), game: GameConfig = GameConfig(),
                  reward: RewardConfig = RewardConfig()) -> tuple[SceneConfig, GameConfig, RewardConfig]:
  """Apply "section.field=value" strings. Sections: game.*, reward.*, and every SceneConfig section (car.*, ball.*,
  arena.*, contacts.<pairing>.*, sim.*, variants.*, carsPerTeam), with or without a leading "scene.". "scale=<m per
  uu>" rescales the whole scene first (withScale), whatever its position in the list."""
  for item in settings:
    key, _, value = item.partition("=")
    if key.strip().removeprefix("scene.") == "scale":
      scene = withScale(scene, float(value))
  for item in settings:
    key, sep, value = item.partition("=")
    if not sep:
      raise ValueError(f"setting {item!r} must look like section.field=value")
    key = key.strip().removeprefix("scene.")
    root, _, rest = key.partition(".")
    if key == "scale":
      continue
    if root == "game":
      game = override(game, rest, value)
    elif root == "reward":
      reward = override(reward, rest, value)
    else:
      scene = override(scene, key, value)
  return scene, game, reward

def withScale(scene: SceneConfig, scale: float) -> SceneConfig:
  """The scene at another RL scale (m per uu): every length and speed times scale / UU, masses unchanged, motor torque
  rescaled so acceleration keeps RL's proportions."""
  k = scale / UU
  a = scene.arena
  arena = replace(a, length=a.length * k, width=a.width * k, wallHeight=a.wallHeight * k, chamfer=a.chamfer * k,
                  goalWidth=a.goalWidth * k, goalHeight=a.goalHeight * k, goalDepth=a.goalDepth * k)
  car = scaleCarSize(scene.car, k)
  car = replace(car, topSpeed=car.topSpeed * k, stallTorque=car.stallTorque * k * k, wheelDamping=car.wheelDamping * k * k)
  contacts = replace(scene.contacts, ballFloor=replace(scene.contacts.ballFloor, rolling=scene.contacts.ballFloor.rolling * k))
  return replace(scene, arena=arena, car=car, ball=replace(scene.ball, radius=scene.ball.radius * k), contacts=contacts)

def scaleCarSize(car: CarConfig, k: float) -> CarConfig:
  """Every car dimension times k; mass and motor unchanged."""
  return replace(car, length=car.length * k, width=car.width * k, height=car.height * k, wheelRadius=car.wheelRadius * k,
                 wheelbase=car.wheelbase * k, track=car.track * k, axleDrop=car.axleDrop * k, comHeight=car.comHeight * k)
