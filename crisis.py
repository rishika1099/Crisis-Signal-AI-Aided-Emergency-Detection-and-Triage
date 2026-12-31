"""One launcher for the offline research workflows."""

import runpy
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent / "crisissignal"
ALIASES = {
    "help": ("help_requests",),
    "help-benchmark": ("help_eval",),
    "incidents": ("incidents_eval",),
    "cluster": ("incidents_eval", "--batch"),
    "benchmark": ("intent_validate", "--transfer"),
    "review": ("review_incidents", "--advice-screen"),
    "score": ("predict_incident", "--transfer"),
}
USAGE = """Usage: python crisis.py COMMAND [options]

  course      Train the reconstructed NLTK and GRU baseline
  combined_eval  Compare three systems on cached historical US events
  combined    Build the local review dashboard, optionally with --input posts.json
  help        Find immediate requests in an archived JSON array
  help_tune    Fine-tune BGE on cached US archives
  help_transfer  Compare rules and tuned triage on held-out events
  help-benchmark  Replay historical US posts and score request detection
  incidents   Benchmark historical incidents and build the offline review dashboard
  cluster     Group an archived JSON array without event labels
  benchmark   Refit and evaluate on held-out US events
  review      Review a local JSON batch with optional screening fields
  score       Score a local JSON array of strings
  list        Show all research scripts by directory

After preparing the archives, use any script name as a command.
Example: python crisis.py intent_retrain --high-recall
"""


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(USAGE)
        return
    files = sorted(p for p in PACKAGE.glob("*/*.py") if p.name != "__init__.py")
    command = sys.argv[1]
    if command == "list":
        for group in sorted({p.parent.name for p in files}):
            print(group, " ".join(p.stem for p in files if p.parent.name == group))
        return
    script, *flags = ALIASES.get(command, (command.removesuffix(".py"),))
    matches = [p for p in files if p.stem == script]
    if len(matches) != 1:
        raise SystemExit(
            f"Unknown or ambiguous script {script!r}. Try python crisis.py list"
        )
    path = matches[0]
    sys.argv = [str(path), *flags, *sys.argv[2:]]
    runpy.run_module(f"crisissignal.{path.parent.name}.{script}", run_name="__main__")


if __name__ == "__main__":
    main()
