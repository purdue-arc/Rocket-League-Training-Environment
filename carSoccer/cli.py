import argparse, carSoccer.config as cfg

def addSettingsArgs(parser: argparse.ArgumentParser) -> None:
  """--set / --car-scale / --ball-scale, shared by the watch, evaluate and train scripts."""
  parser.add_argument("--set", nargs="+", default=[], metavar="SECTION.FIELD=VALUE",
                      help="override any config value, e.g. --set car.mass=5 ball.radius=0.2 arena.goalDepth=0.8 "
                           "contacts.ballFloor.restitution=0.7 game.matchSeconds=30 reward.still=1")
  parser.add_argument("--car-scale", type=float, default=None, help="multiply every car dimension (not mass)")
  parser.add_argument("--ball-scale", type=float, default=None, help="multiply the ball radius (not mass)")

def settingsFromArgs(args: argparse.Namespace) -> list[str]:
  """The --set strings, with --car-scale / --ball-scale turned into explicit values, so a checkpoint stores exactly
  what it was trained on. Scales apply to the config after --set."""
  settings = list(args.set)
  scene, _, _ = cfg.applySettings(settings)
  if args.car_scale is not None:
    car = cfg.scaleCarSize(scene.car, args.car_scale)
    for name in ("length", "width", "height", "wheelRadius", "wheelbase", "track", "axleDrop", "comHeight"):
      settings.append(f"car.{name}={getattr(car, name):.6g}")
  if args.ball_scale is not None:
    settings.append(f"ball.radius={scene.ball.radius * args.ball_scale:.6g}")
  return settings

def describe(scene: cfg.SceneConfig) -> str:
  c, b, a = scene.car, scene.ball, scene.arena
  return (f"car {c.length:.3f} x {c.width:.3f} m, wheels r {c.wheelRadius:.3f} m, {c.mass:g} kg | "
          f"ball r {b.radius:.3f} m, {b.mass:g} kg | field {a.length:.2f} x {a.width:.2f} m, "
          f"goal {a.goalWidth:.2f} x {a.goalHeight:.2f} x {a.goalDepth:.2f} m, walls {a.wallHeight:.2f} m{" with a roof" if a.roof else ""}")

STARTS = {"standard": 0.0, "mixed": 0.5, "scattered": 1.0}   # --starts -> chance a kickoff is a scattered start

def addModeArgs(parser: argparse.ArgumentParser) -> None:
  """Team size, starts and information modes, shared by the train, watch and evaluate scripts. All default to None:
  the script's own default, or for a checkpoint, what it was trained with."""
  parser.add_argument("--team-size", type=int, default=None, help="cars per team, 1 to 5")
  parser.add_argument("--starts", choices=list(STARTS), default=None,
                      help="standard: RL kickoff spots every kickoff; scattered: random positions mid-play; mixed: half each")
  parser.add_argument("--perfect", action="store_true", default=None,
                      help="agents see the true game state: no sensor noise, lag or dropouts, no command latency")
