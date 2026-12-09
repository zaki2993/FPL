"""Run the live update one time before each FPL deadline, then publish docs/ (the systemd timer runs this).

Usage:
  .venv/bin/python src/auto_update.py           run live.py if the next deadline is near, else do nothing
  .venv/bin/python src/auto_update.py --force   run live.py now

The timer starts this script every 3 hours. The script runs live.py when the next deadline is between
MIN_LEFT and WINDOW away and docs/team.json is not from this window yet. Thus it runs one time for each
gameweek, also for a midweek gameweek. One run a gameweek keeps the football-data downloads low.
After the run it commits docs/ and pushes master. It does nothing on another branch, or when docs/ has
changes before the run (they can be your own work).
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import fetch

ROOT = Path(__file__).resolve().parent.parent
TEAM = ROOT / "docs" / "team.json"
WINDOW = timedelta(hours=24)  # run in the last 24 hours before the deadline (fresh injury news)
MIN_LEFT = timedelta(hours=2)  # a run takes some minutes: do not start too near the deadline


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def next_event(now):
    """The next gameweek with a deadline after now, from the FPL API."""
    events = json.loads(fetch.get(fetch.FPL_URL.format(path="bootstrap-static/")))["events"]
    future = [e for e in events if datetime.fromisoformat(e["deadline_time"].replace("Z", "+00:00")) > now]
    return min(future, key=lambda e: e["deadline_time"]) if future else None


def already_done(gw, deadline):
    """True when docs/team.json is for this gameweek and was made inside the window."""
    try:
        team = json.loads(TEAM.read_text(encoding="utf-8"))
        made = datetime.fromisoformat(team["snapshot_time"].replace("Z", "+00:00"))
    except (OSError, KeyError, ValueError):
        return False
    return team.get("next_gw") == gw and made >= deadline - WINDOW


def main():
    parser = argparse.ArgumentParser(description="Run live.py before each FPL deadline and publish docs/.")
    parser.add_argument("--force", action="store_true", help="run now, also outside the window")
    args = parser.parse_args()

    now = datetime.now(timezone.utc)
    event = next_event(now)
    if event is None:
        print("No deadline after now: the season is over.")
        return
    gw = int(event["id"])
    deadline = datetime.fromisoformat(event["deadline_time"].replace("Z", "+00:00"))
    left = deadline - now
    print(f"Next: GW{gw}, deadline {event['deadline_time']} ({left.total_seconds() / 3600:.1f} hours from now)")
    if not args.force:
        if left > WINDOW or left < MIN_LEFT:
            print("Not inside the window. Nothing to do.")
            return
        if already_done(gw, deadline):
            print(f"docs/ already has GW{gw} from this window. Nothing to do.")
            return

    branch = git("branch", "--show-current")
    if branch != "master":
        raise SystemExit(f"The checkout is on branch {branch}, not master. Stop.")
    if git("status", "--porcelain", "--", "docs"):
        raise SystemExit("docs/ has changes before the run. Commit or remove them first. Stop.")

    subprocess.run([sys.executable, str(ROOT / "src" / "live.py")], cwd=ROOT, check=True)

    git("add", "--", "docs")
    if not git("diff", "--cached", "--name-only", "--", "docs"):
        print("live.py changed nothing in docs/. Nothing to publish.")
        return
    git("commit", "-m", f"GW{gw} update", "--", "docs")
    git("push", "origin", "master")
    print(f"Published GW{gw}.")


if __name__ == "__main__":
    main()
