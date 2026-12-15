"""Build a checkpoint.

    python scripts/build.py baseline --lang my
    python scripts/build.py symmetric --lang my --order prune_then_ft
    python scripts/build.py asymmetric --lang th
    python scripts/build.py decoder --source my_only
    python scripts/build.py widening --lang my --layout en-union
    python scripts/build.py widening --lang my --layout union-target
    python scripts/build.py nli

Existing destination directories are left in place unless the command is
given --force. Training is not started by importing this package.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


COMMANDS = {
    "baseline": "VocabReduction.build.baseline",
    "symmetric": "VocabReduction.build.symmetric",
    "asymmetric": "VocabReduction.build.asymmetric",
    "decoder": "VocabReduction.build.decoder",
    "widening": "VocabReduction.build.widening",
    "nli": "VocabReduction.build.nli",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print(__doc__)
        print("Commands:", ", ".join(COMMANDS))
        return
    name = sys.argv[1]
    if name not in COMMANDS:
        raise SystemExit(f"Unknown command {name}. Choose from {', '.join(COMMANDS)}.")
    sys.argv = [f"{sys.argv[0]} {name}", *sys.argv[2:]]
    module = __import__(COMMANDS[name], fromlist=["main"])
    module.main()


if __name__ == "__main__":
    main()
