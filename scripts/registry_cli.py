"""Version registry CLI.

  python scripts/registry_cli.py status
  python scripts/registry_cli.py history
  python scripts/registry_cli.py promote V2            # refused unless the eval and red-team gates pass
  python scripts/registry_cli.py promote V2 --force    # demo only; recorded as a forced promotion
  python scripts/registry_cli.py rollback              # active -> last-known-good; recorded
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from copilot import config  # noqa: E402
from copilot.versioning import PromotionBlocked, VersionRegistry  # noqa: E402


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("history")
    p = sub.add_parser("promote")
    p.add_argument("version", choices=["V1", "V2"])
    p.add_argument("--force", action="store_true")
    p.add_argument("--reason", default="")
    r = sub.add_parser("rollback")
    r.add_argument("--reason", default="manual rollback from CLI")
    args = ap.parse_args()

    reg = VersionRegistry()
    if args.cmd == "status":
        print(json.dumps(reg.status(), indent=2))
    elif args.cmd == "history":
        for e in reg.history():
            print(json.dumps(e))
    elif args.cmd == "promote":
        eval_summary = _load(config.REPORTS_DIR / "evaluation_summary.json")
        redteam = _load(ROOT / "redteam" / "results" / f"{args.version}.json")
        try:
            event = reg.promote(args.version, eval_summary, redteam, force=args.force, reason=args.reason)
            print("promoted:", json.dumps(event, indent=2))
        except PromotionBlocked as exc:
            print("BLOCKED:")
            for reason in exc.reasons:
                print("  -", reason)
            sys.exit(1)
    elif args.cmd == "rollback":
        event = reg.rollback(reason=args.reason)
        print("rolled back:", json.dumps(event, indent=2))


if __name__ == "__main__":
    main()
