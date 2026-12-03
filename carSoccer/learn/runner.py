import csv, dataclasses, json, math, os, time, torch
from carSoccer.learn.checkpoints import TrainConfig, buildEnv, buildModel, configFromDict, loadCheckpoint, loadPolicy
from carSoccer.learn.play import ModelController, evaluate, makeController
from carSoccer.learn.trainers import PPOTrainer, SACTrainer, Trainer

__all__ = ["Learner", "TrainConfig", "configFromDict", "loadPolicy"]

def widenCsv(path: str, header: list[str]) -> list[str]:
  """Rewrite a CSV under a wider header (old rows get blanks in the new columns); returns the header."""
  with open(path, newline="") as f:
    rows = list(csv.DictReader(f))
  with open(path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=header, restval="")
    writer.writeheader()
    writer.writerows(rows)
  return header

class Learner:
  """Play -> learn (PPO or SAC) -> log, one line of metrics per iteration (runs/<name>/progress.csv). Every evalEvery
  iterations the deterministic policy plays evalOpponent (runs/<name>/eval.csv); the best result so far is kept as
  best.pt and the most recent weights as latest.pt. No other checkpoints are written."""

  def __init__(self, train: TrainConfig, resume: str | None = None):
    self.train = train
    torch.manual_seed(train.seed)
    torch.set_num_threads(train.torchThreads)
    self.env = buildEnv(train)
    self.model = buildModel(self.env, train)
    self.trainer: Trainer = (SACTrainer(self.env, self.model, train.sac) if train.algo == "sac" else
                             PPOTrainer(self.env, self.model, train.steps, train.ppo))
    self.evalEnv = buildEnv(train, numWorlds=train.evalWorlds, seed=train.seed + 1000)
    self.evalOpponent = makeController(train.evalOpponent, self.evalEnv)
    self.iteration, self.envSteps, self.bestScore, self.elapsed = 0, 0, -math.inf, 0.0   # elapsed: wall-clock s, across resumes
    self.dir = os.path.join(train.outDir, train.name)
    os.makedirs(self.dir, exist_ok=True)
    if resume:
      self.load(resume)
    elif train.init:
      self.model.load_state_dict(loadCheckpoint(train.init)["model"])   # weights and observation normalisers only

  def learn(self) -> None:
    csvPath = os.path.join(self.dir, "progress.csv")
    newFile = not os.path.exists(csvPath)
    header = None if newFile else open(csvPath).readline().strip().split(",")
    sessionStart, elapsedBefore = time.perf_counter(), self.elapsed
    with open(csvPath, "a", newline="") as f:
      writer = None
      limit = self.train.iterations
      while limit <= 0 or self.iteration < limit:
        start = time.perf_counter()
        stats, metrics = self.trainer.iterate()
        took = time.perf_counter() - start
        steps = self.train.numWorlds * self.trainer.steps * self.env.actionRepeat
        self.iteration += 1
        self.envSteps += steps
        self.elapsed = elapsedBefore + time.perf_counter() - sessionStart
        row = {"iteration": self.iteration, "envSteps": self.envSteps, "wallMinutes": self.elapsed / 60,
               "envStepsPerSec": steps / took, "iterationSec": took, **stats, **metrics}
        if writer is None:
          if header and set(row) - set(header):          # new columns since the file was started: widen its header
            header = widenCsv(csvPath, header + [k for k in row if k not in header])
          writer = csv.DictWriter(f, fieldnames=header or list(row), restval="", extrasaction="ignore")
          if newFile:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        self.report(row)
        last = self.iteration == limit
        if self.iteration % self.train.evalEvery == 0 or last:
          self.evaluate()
        self.save("latest.pt")               # every iteration, so stopping or changing the scene never loses progress
    self.env.close()
    self.evalEnv.close()

  def evaluate(self) -> None:
    """Score = goal difference per match against the fixed opponent, touches as a small tie-break."""
    self.model.eval()
    result = evaluate(self.evalEnv, ModelController(self.model, self.evalEnv), self.evalOpponent, self.train.evalMatches)
    self.model.train()
    score = result["goalsFor"] - result["goalsAgainst"] + 0.001 * result["blueTouchesPerCarMin"]
    best = score > self.bestScore
    if best:
      self.bestScore = score
      self.save("best.pt")
    print(f"  eval vs {self.train.evalOpponent}: win {result['win']:.0%} draw {result['draw']:.0%} loss {result['loss']:.0%} | "
          f"goals {result['goalsFor']:.2f} - {result['goalsAgainst']:.2f} | touches {result['blueTouchesPerCarMin']:.1f} vs "
          f"{result['orangeTouchesPerCarMin']:.1f} per car-min{'  -> new best.pt' if best else ''}", flush=True)
    path = os.path.join(self.dir, "eval.csv")
    row = {"iteration": self.iteration, "envSteps": self.envSteps, "score": score, "best": best, **result}
    newFile = not os.path.exists(path)
    header = None if newFile else open(path).readline().strip().split(",")
    with open(path, "a", newline="") as f:
      writer = csv.DictWriter(f, fieldnames=header or list(row), restval="", extrasaction="ignore")
      if newFile:
        writer.writeheader()
      writer.writerow(row)

  LEARN_KEYS = {"ppo": ("kl", "clipFrac", "entropy", "std", "explainedVariance"),
                "sac": ("updates", "criticLoss", "alpha", "entropy", "q", "bufferFill")}

  def report(self, r: dict) -> None:
    parts = " ".join(f"{k[2:]} {v:+.1f}" for k, v in r.items() if k.startswith("r_"))
    learn = " ".join(f"{k} {r[k]:.3g}" for k in self.LEARN_KEYS[self.train.algo] if k in r)
    print(f"it {r['iteration']:4d} | {r['envSteps'] / 1e6:6.2f}M steps {r['envStepsPerSec']:6.0f}/s | "
          f"touch/car-min {r['touchesPerCarMin']:5.2f} goals/world-min {r['goalsPerWorldMin']:5.3f} "
          f"idle {r['idleFrac']:4.0%} speed {r['carSpeed']:4.2f} m/s | reward/car-min {parts} | {learn}", flush=True)

  def save(self, name: str) -> None:
    ckpt = {
      "model": self.model.state_dict(), **self.trainer.state(),
      "iteration": self.iteration, "envSteps": self.envSteps, "config": dataclasses.asdict(self.train),
      "bestScore": self.bestScore, "elapsed": self.elapsed,
    }
    torch.save(ckpt, os.path.join(self.dir, name))
    with open(os.path.join(self.dir, "config.json"), "w") as f:
      json.dump(dataclasses.asdict(self.train), f, indent=2)

  def load(self, path: str) -> None:
    ckpt = loadCheckpoint(path)
    self.model.load_state_dict(ckpt["model"])
    self.trainer.load(ckpt)
    self.iteration, self.envSteps = ckpt["iteration"], ckpt["envSteps"]
    self.bestScore = ckpt.get("bestScore", -math.inf)
    self.elapsed = ckpt.get("elapsed", 0.0)
