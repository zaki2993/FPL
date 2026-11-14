"""Download the raw data: FotMob match pages and vaastav FPL files.

Usage:
  python src/fetch.py              download everything that is missing
  python src/fetch.py --limit 5    download only 5 match pages (a test)
  python src/fetch.py --check      count the saved files, download nothing

The script saves each file one time and never writes over a saved file.
When you stop and start it again, it continues from the last saved file.

The current season (2026/27) is not finished. Its fixture list, vaastav
files and FPL API data change each week, so each run saves a new copy with
the date. The FPL API has the newest gameweeks. vaastav is often behind.
FotMob changes xG some days after a match. Thus the script downloads a match
page only when the match is 3 or more days old.
"""
import argparse
import csv
import glob
import gzip
import http.client
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")

SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
CURRENT = "2026-27"
TODAY = date.today().isoformat()
LEAGUE_ID = 47  # Premier League on FotMob
MATCHES_PER_SEASON = 380
DELAY = 1.0  # seconds between requests
MATCH_AGE = timedelta(days=3)  # wait this long after a match before the download
MAX_ERRORS = 5  # stop after this number of errors in a row (FotMob can block us)

FIXTURES_URL = "https://www.fotmob.com/leagues/47/matches?season={label}"
MATCH_URL = "https://www.fotmob.com/match/{id}"
VAASTAV_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}/{file}"
FPL_URL = "https://fantasy.premierleague.com/api/{path}"  # the official FPL API, current season only

# The vaastav files, and the columns that each file must have.
VAASTAV_FILES = {
    "gws/merged_gw.csv": ["element", "GW", "fixture", "total_points", "minutes", "value", "kickoff_time"],
    "players_raw.csv": ["id", "first_name", "second_name", "team", "element_type"],
    "teams.csv": ["id", "name", "short_name"],
    "fixtures.csv": ["id", "event", "kickoff_time", "team_h", "team_a"],
}

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/130 Safari/537.36"}
NEXT_DATA = re.compile(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', re.S)


def fotmob_label(season):
    """'2020-21' -> '2020-2021' (the FotMob season name)."""
    y = int(season[:4])
    return f"{y}-{y + 1}"


def wait():
    time.sleep(DELAY + random.uniform(0, 0.5))


def get(url, tries=4):
    """Download a URL. On an error, wait and try again."""
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            code = getattr(e, "code", None)
            if code == 404 or i == tries - 1:
                raise
            pause = 60 if code == 429 else 5 * (i + 1)
            print(f"  {e} for {url}, wait {pause} s")
            time.sleep(pause)


def next_data(html):
    """Get the JSON data from a FotMob page."""
    m = NEXT_DATA.search(html.decode("utf-8"))
    if not m:
        raise ValueError("the page has no __NEXT_DATA__")
    return json.loads(m.group(1))


def save(path, data):
    """Write the file in one step, so that a stopped run leaves no half file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def fixtures_path(season):
    name = f"{season}_{TODAY}" if season == CURRENT else season
    return os.path.join(RAW, "fotmob", "fixtures", f"{name}.json")


def latest_fixtures_path(season):
    """The newest saved fixture list of a season, or None."""
    files = sorted(glob.glob(os.path.join(RAW, "fotmob", "fixtures", f"{season}*.json")))
    return files[-1] if files else None


def match_path(season, match_id):
    return os.path.join(RAW, "fotmob", "matches", season, f"{match_id}.json.gz")


def vaastav_path(season, file):
    folder = os.path.join(season, TODAY) if season == CURRENT else season
    return os.path.join(RAW, "vaastav", folder, file)


def fetch_fixtures(season):
    """Save the FotMob fixture list of a season. Return the list of matches."""
    path = fixtures_path(season)
    if not os.path.exists(path):
        props = next_data(get(FIXTURES_URL.format(label=fotmob_label(season))))["props"]["pageProps"]
        details = props["details"]
        want = fotmob_label(season).replace("-", "/")
        if details["id"] != LEAGUE_ID or details["selectedSeason"] != want:
            raise ValueError(f"FotMob gave {details['id']} {details['selectedSeason']}, not {want}")
        matches = props["fixtures"]["allMatches"]
        # A stopped match (2023/24 Bournemouth v Luton) is in the list 2 times.
        ids = {m["id"] for m in matches if not m["status"].get("cancelled")}
        if len(ids) != MATCHES_PER_SEASON:
            raise ValueError(f"the fixture list has {len(ids)} matches, not {MATCHES_PER_SEASON}")
        save(path, json.dumps(matches).encode("utf-8"))
        wait()
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_page(page, match_id):
    """Stop a wrong or empty page before it is saved."""
    props = page["props"]["pageProps"]
    general = props["general"]
    if str(general["matchId"]) != str(match_id) or general["leagueId"] != LEAGUE_ID:
        raise ValueError(f"the page is for match {general['matchId']}, league {general['leagueId']}")
    content = props.get("content") or {}
    if not content.get("playerStats"):
        raise ValueError("the page has no player stats")
    lineup = content.get("lineup") or {}
    for side in ("homeTeam", "awayTeam"):
        if not (lineup.get(side) or {}).get("starters"):
            raise ValueError(f"the page has no lineup for {side}")


def fetch_match(season, match_id):
    """Save the FotMob page data of one match as .json.gz."""
    page = next_data(get(MATCH_URL.format(id=match_id)))
    check_page(page, match_id)
    save(match_path(season, match_id), gzip.compress(json.dumps(page).encode("utf-8")))


def fetch_vaastav(season):
    for file, columns in VAASTAV_FILES.items():
        path = vaastav_path(season, file)
        if os.path.exists(path):
            continue
        data = get(VAASTAV_URL.format(season=season, file=file))
        header = next(csv.reader([data.decode("utf-8", errors="replace").splitlines()[0]]))
        missing = [c for c in columns if c not in header]
        if missing:
            raise ValueError(f"{season} {file} has no columns {missing}")
        save(path, data)
        wait()


def fpl_path(file):
    return os.path.join(RAW, "fpl_api", CURRENT, TODAY, file)


def fetch_fpl():
    """Save the FPL API data of the current season, one copy each day.

    vaastav updates the current season only from time to time.
    The FPL API always has the newest gameweeks.
    """
    for file, path in [("bootstrap-static.json", "bootstrap-static/"), ("fixtures.json", "fixtures/")]:
        if not os.path.exists(fpl_path(file)):
            data = get(FPL_URL.format(path=path))
            json.loads(data)  # stop if the answer is not JSON
            save(fpl_path(file), data)
            wait()

    out = fpl_path("element-summary.json.gz")
    if os.path.exists(out):
        return
    with open(fpl_path("bootstrap-static.json"), encoding="utf-8") as f:
        ids = [p["id"] for p in json.load(f)["elements"]]
    print(f"FPL API: {len(ids)} players to download")
    players = {}
    for i, pid in enumerate(ids, 1):
        summary = json.loads(get(FPL_URL.format(path=f"element-summary/{pid}/")))
        if "history" not in summary:
            raise ValueError(f"FPL API player {pid} has no history")
        players[str(pid)] = summary
        if i % 100 == 0 or i == len(ids):
            print(f"  {i}/{len(ids)} players")
        wait()
    # Save all players in one file, only when all are downloaded.
    save(out, gzip.compress(json.dumps(players).encode("utf-8")))


def ready(matches):
    """The matches that finished 3 or more days ago."""
    now = datetime.now(timezone.utc)
    out = []
    for m in matches:
        status = m["status"]
        if not status.get("finished") or status.get("cancelled"):
            continue
        kickoff = datetime.fromisoformat(status["utcTime"].replace("Z", "+00:00"))
        if now - kickoff >= MATCH_AGE:
            out.append(m)
    return out


def check():
    """Print what is saved for each season."""
    print("season   matches  ready  saved  gameweeks")
    for season in SEASONS:
        path = latest_fixtures_path(season)
        if not path:
            print(f"{season}  no fixture list")
            continue
        with open(path, encoding="utf-8") as f:
            matches = json.load(f)
        done = ready(matches)
        saved = sum(os.path.exists(match_path(season, m["id"])) for m in done)
        gws = "-"
        gw_files = sorted(glob.glob(os.path.join(RAW, "vaastav", season, "**", "merged_gw.csv"), recursive=True))
        if gw_files:
            with open(gw_files[-1], newline="", encoding="utf-8", errors="replace") as f:
                gws = len({row["GW"] for row in csv.DictReader(f)})
        print(f"{season}  {len(matches):7}  {len(done):5}  {saved:5}  {gws:>9}")

    files = sorted(glob.glob(os.path.join(RAW, "fpl_api", CURRENT, "*", "element-summary.json.gz")))
    if files:
        with gzip.open(files[-1]) as f:
            players = json.load(f)
        rounds = {h["round"] for p in players.values() for h in p["history"]}
        print(f"FPL API {CURRENT}: {len(players)} players, {len(rounds)} gameweeks ({files[-1].split(os.sep)[-2]})")
    else:
        print(f"FPL API {CURRENT}: no data")


def main():
    parser = argparse.ArgumentParser(description="Download the raw data.")
    parser.add_argument("--limit", type=int, help="download only this number of match pages")
    parser.add_argument("--check", action="store_true", help="count the saved files only")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be 1 or more")

    if args.check:
        check()
        return

    errors = []  # the parts that failed
    try:
        fetch_fpl()
    except Exception as e:
        errors.append("FPL API")
        print(f"FPL API failed: {e}")

    todo = []
    for season in SEASONS:
        try:
            fetch_vaastav(season)
            done = ready(fetch_fixtures(season))
        except Exception as e:
            errors.append(season)
            print(f"{season} failed: {e}")
            continue
        missing = [m["id"] for m in done if not os.path.exists(match_path(season, m["id"]))]
        print(f"{season}: {len(done)} matches ready, {len(missing)} to download")
        todo += [(season, mid) for mid in missing]

    if args.limit is not None:
        todo = todo[:args.limit]
    failed = []
    errors_in_row = 0
    for i, (season, mid) in enumerate(todo, 1):
        try:
            fetch_match(season, mid)
            errors_in_row = 0
        except Exception as e:
            failed.append(mid)
            errors_in_row += 1
            print(f"  match {mid} failed: {e}")
            if errors_in_row == MAX_ERRORS:
                print(f"{MAX_ERRORS} errors in a row. FotMob can block us. Stop.")
                break
        if i % 50 == 0 or i == len(todo):
            print(f"{i}/{len(todo)} match pages, {len(failed)} failed")
        wait()

    if failed:
        errors.append(f"{len(failed)} match pages")
        print(f"{len(failed)} pages failed. Run the script again to try them again.")
    check()
    if errors:
        print(f"Failed: {', '.join(errors)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
