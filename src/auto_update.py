"""Run the live update one time before each FPL deadline, then publish docs/ (the systemd timer runs this).

Usage:
  .venv/bin/python src/auto_update.py           run live.py if the next deadline is near, else do nothing
  .venv/bin/python src/auto_update.py --force   run live.py now

The timer starts this script every 3 hours. The script runs live.py when the next deadline is between
MIN_LEFT and WINDOW away and docs/team.json is not from this window yet. Thus it runs one time for each
gameweek, also for a midweek gameweek. One run a gameweek keeps the football-data downloads low.
After the run it commits docs/ and pushes master. A later check pushes again if a push failed.
It stops on another branch, when docs/ has changes that are not committed (your own work, or a
failed run), or when master has commits that are not on GitHub and change files outside docs/. After the last deadline it runs one more time, when the last gameweek is final, to score it.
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
SEASON_END = timedelta(days=14)  # after the last deadline, try the season end run for 14 days only


def git(*args):
    # stderr is not captured: it goes to the journal, so a failed push shows its reason.
    return subprocess.run(["git", "-C", str(ROOT), *args], stdout=subprocess.PIPE, text=True,
                          check=True).stdout.strip()


def deadline_of(event):
    return datetime.fromisoformat(event["deadline_time"].replace("Z", "+00:00"))


def read_team():
    """docs/team.json, or {} when it is missing or broken."""
    try:
        return json.loads(TEAM.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def already_done(gw, deadline):
    """True when docs/team.json is for this gameweek and was made inside the window."""
    team = read_team()
    try:
        made = datetime.fromisoformat(team["snapshot_time"].replace("Z", "+00:00"))
    except (KeyError, ValueError):
        return False
    return team.get("next_gw") == gw and made >= deadline - WINDOW


def check_only_docs(rev):
    """Stop when a commit up to rev that is not on GitHub changes a file outside docs/.
    The script publishes only the site, never your code."""
    files = git("log", "--format=", "--name-only", f"origin/master..{rev}").splitlines()
    other = sorted({f for f in files if f and not f.startswith("docs/")})
    if other:
        raise SystemExit(f"master has commits that are not on GitHub and change files outside docs/ "
                         f"({', '.join(other[:5])}). Push them or move them to a branch first. Stop.")


def check_master():
    branch = git("branch", "--show-current")
    if branch != "master":
        raise SystemExit(f"The checkout is on branch {branch}, not master. Stop.")


def check_checkout():
    """Stop unless the checkout is on master, docs/ has no change that is not committed, and the
    commits that are not on GitHub change only docs/."""
    check_master()
    if git("status", "--porcelain", "--", "docs"):
        raise SystemExit("docs/ has changes that are not committed (your work, or a failed run). "
                         "Commit or remove them first. Stop.")
    check_only_docs("master")


def push_pending():
    """Push master when it has commits that are not on GitHub yet (for example after a failed push).
    Check the commits right before the push, and push exactly the checked commit."""
    sha = git("rev-parse", "master")
    if git("rev-list", "--count", f"origin/master..{sha}") == "0":
        return
    check_only_docs(sha)
    git("push", "origin", f"{sha}:refs/heads/master")
    print("Pushed master.")


def retry_publish():
    """For a run that is already done: on master, push the site if an earlier push or run failed."""
    if git("branch", "--show-current") != "master":
        return
    if git("status", "--porcelain", "--", "docs") or git("rev-list", "--count", "origin/master..master",
                                                         "--", "docs") != "0":
        check_checkout()  # a failed run can leave changes: show it now, not at the next gameweek
        push_pending()


def sync_master():
    """Fast-forward local master to origin/master when local has no unpushed commits."""
    git("fetch", "origin", "master")
    behind = int(git("rev-list", "--count", "master..origin/master"))
    ahead = int(git("rev-list", "--count", "origin/master..master"))
    if behind > 0 and ahead == 0:
        if git("status", "--porcelain", "--untracked-files=no"):
            raise SystemExit("Local master is behind GitHub and has uncommitted edits. "
                             "Commit or stash them first. Stop.")
        git("merge", "--ff-only", "origin/master")
        print("Pulled origin/master.")


def run_and_publish(message):
    check_checkout()
    sync_master()
    subprocess.run([sys.executable, str(ROOT / "src" / "live.py")], cwd=ROOT, check=True)
    check_master()  # the run takes minutes: the checkout can change in that time
    git("add", "--", "docs")
    if git("diff", "--cached", "--name-only", "--", "docs"):
        git("commit", "-m", message, "--", "docs")
    else:
        print("live.py changed nothing in docs/.")
    push_pending()


def main():
    parser = argparse.ArgumentParser(description="Run live.py before each FPL deadline and publish docs/.")
    parser.add_argument("--force", action="store_true", help="run now, also outside the window")
    args = parser.parse_args()

    now = datetime.now(timezone.utc)
    events = json.loads(fetch.get(fetch.FPL_URL.format(path="bootstrap-static/")))["events"]
    future = [e for e in events if deadline_of(e) > now]
    if not future:
        # After the last deadline: one more run when the last gameweek is final, to score it in the track record.
        last = max(events, key=lambda e: e["id"])
        if now > deadline_of(last) + SEASON_END:
            print("The season is over. Nothing to do.")
        elif read_team().get("status") == "season_complete":
            print("The season is over and the last run is done.")
            retry_publish()
        elif not (last.get("finished") and last.get("data_checked")):
            print(f"The season is over. GW{last['id']} is not final yet. Nothing to do.")
        else:
            run_and_publish("Season end update")
        return

    event = min(future, key=deadline_of)
    gw, deadline = int(event["id"]), deadline_of(event)
    left = deadline - now
    print(f"Next: GW{gw}, deadline {event['deadline_time']} ({left.total_seconds() / 3600:.1f} hours from now)")
    if not args.force:
        if left > WINDOW:
            print("Not inside the window. Nothing to do.")
            return
        if already_done(gw, deadline):
            print(f"docs/ already has GW{gw} from this window.")
            retry_publish()
            return
        if left < MIN_LEFT:
            print("Too near the deadline to start a run. Nothing to do.")
            return
    run_and_publish(f"GW{gw} update")
    print(f"Published GW{gw}.")


if __name__ == "__main__":
    main()
