"""Live training dashboard on localhost: graphs of every run in runs/, refreshed while training writes to them.

Run from the project root (in a second terminal while training):
  python scripts/dashboard.py              # then open http://127.0.0.1:8050
  python scripts/dashboard.py --port 9000 --open
Reads runs/<name>/progress.csv and runs/<name>/eval.csv; nothing is uploaded anywhere.
"""
import argparse, csv, json, os, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")

def readCsv(path: str) -> dict[str, list]:
  """Columns of a run CSV as lists of numbers (None for blanks). When a run is resumed from an earlier checkpoint the
  iteration count goes back; every row from that point on in the abandoned branch is dropped, so the graphs show
  only the history the run actually continued from."""
  if not os.path.exists(path):
    return {}
  with open(path, newline="") as f:
    rows = []
    for row in csv.DictReader(f):
      iteration = float(row["iteration"])
      while rows and float(rows[-1]["iteration"]) >= iteration:
        rows.pop()
      rows.append(row)
  columns = {}
  for row in rows:
    for key, value in row.items():
      if key is None:
        continue
      try:
        number = float(value) if value not in ("", None) else None
      except ValueError:
        number = 1.0 if value == "True" else 0.0 if value == "False" else None
      columns.setdefault(key, []).append(number)
  return columns

class Handler(BaseHTTPRequestHandler):
  runsDir = "runs"

  def send(self, body: bytes, contentType: str, status: int = 200) -> None:
    self.send_response(status)
    self.send_header("Content-Type", contentType)
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    self.wfile.write(body)

  def do_GET(self) -> None:
    path = unquote(self.path.split("?")[0])
    if path == "/":
      with open(PAGE, "rb") as f:
        return self.send(f.read(), "text/html; charset=utf-8")
    if path == "/api/runs":
      runs = []
      for name in os.listdir(self.runsDir) if os.path.isdir(self.runsDir) else []:
        progress = os.path.join(self.runsDir, name, "progress.csv")
        if os.path.exists(progress):
          runs.append({"name": name, "modified": os.path.getmtime(progress)})
      runs.sort(key=lambda r: -r["modified"])
      return self.send(json.dumps(runs).encode(), "application/json")
    if path.startswith("/api/run/"):
      name = path[len("/api/run/"):]
      runDir = os.path.join(self.runsDir, name)
      if "/" in name or name.startswith(".") or not os.path.isdir(runDir):
        return self.send(b"{}", "application/json", 404)
      data = {"progress": readCsv(os.path.join(runDir, "progress.csv")), "eval": readCsv(os.path.join(runDir, "eval.csv"))}
      configPath = os.path.join(runDir, "config.json")
      if os.path.exists(configPath):
        with open(configPath) as f:
          data["config"] = json.load(f)
      return self.send(json.dumps(data).encode(), "application/json")
    self.send(b"not found", "text/plain", 404)

  def log_message(self, *args) -> None:
    pass                                   # keep the terminal quiet; the page polls every few seconds

def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--runs", default="runs", help="directory holding one folder per run")
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=8050)
  parser.add_argument("--open", action="store_true", help="open the page in your browser")
  args = parser.parse_args()

  Handler.runsDir = args.runs
  server = ThreadingHTTPServer((args.host, args.port), Handler)
  url = f"http://{args.host}:{args.port}"
  print(f"Training dashboard at {url}  (Ctrl+C to stop)", flush=True)
  if args.open:
    webbrowser.open(url)
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    pass

if __name__ == "__main__":
  main()
