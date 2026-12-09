"""Download the raw data: FotMob match pages, vaastav FPL files, the odds and the FPL news copies.

Usage:
  python src/fetch.py              download everything that is missing
  python src/fetch.py --limit 5    download only 5 match pages (a test)
  python src/fetch.py --check      count the saved files, download nothing
  python src/fetch.py --fplcache   download only the FPL news copies
  python src/fetch.py --fplcache --final   download only the 2026/27 copies of the played gameweeks
                                   (for src/final_test.py only)

The script saves each file one time and never writes over a saved file.
When you stop and start it again, it continues from the last saved file.

The current season (2026/27) is not finished. Its fixture list, vaastav
files and FPL API data change each week, so each run saves a new copy with
the date. The FPL API has the newest gameweeks. vaastav is often behind.
FotMob changes xG some days after a match. Thus the script downloads a match
page only when the match is 3 or more days old.

The odds come from football-data.co.uk (E0.csv), for the current season only.
The older seasons are in the footP project (leagues_raw.csv, the same source).

The cup and European matches (for the rest days) come from the FotMob fixture
lists, for the current season only. The older seasons are in the footP project
(other_matches.csv, the same source).

The FPL news copies come from the fplcache project (github.com/Randdalf/fplcache,
Unlicense). It saves the FPL API (bootstrap-static) 4 times each day, from April 2021.
For each gameweek, the script saves the last copy that is before the deadline
(the first kickoff minus 90 minutes). It saves the file as it is, with the time in
the name. The copy has the injury news, the status, the set-piece takers and ep_next.
The script checks that the copy shows the same gameweek as the next one, and that it
is before the FPL deadline in the copy. When a kickoff moved later, the deadline from
the kickoffs is too late: the script then takes an older copy.
2020/21 has copies only from about GW30. 2026/27 is not downloaded (the final test),
except with --final: then only the finished gameweeks of 2026/27, with the real deadlines
of the newest saved FPL API copy.

The old fixture lists come from the history of the vaastav project: one copy of
fixtures.csv for each commit that changed it (about one each gameweek). The name of
the file has the commit time (UTC). The list was downloaded before the commit, so it
was known at that time. features.py uses the last copy before each deadline, so that
a match that was moved after the deadline keeps the time that was known at the deadline.
"""
import argparse
import csv
import glob
import gzip
import http.client
import json
import lzma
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
ODDS_URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"  # E0 = Premier League
CUPS_URL = "https://www.fotmob.com/leagues/{id}/matches?season={label}"
# The cups and European competitions of the English clubs: FotMob ID -> name.
# The footP file has these cups for the old seasons, and the super cups of August 2026.
CUPS = {42: "Champions League", 73: "Europa League", 10216: "Conference League",
        132: "FA Cup", 133: "EFL Cup"}
# The European qualifiers are separate lists on FotMob. The footP file does not have them,
# so the script downloads them for all seasons.
QUALIFIERS = {10611: "Champions League Qualification", 10613: "Europa League Qualification",
              10615: "Conference League Qualification"}

# The vaastav files, and the columns that each file must have.
VAASTAV_FILES = {
    "gws/merged_gw.csv": ["element", "GW", "fixture", "total_points", "minutes", "value", "kickoff_time"],
    "players_raw.csv": ["id", "first_name", "second_name", "team", "element_type"],
    "teams.csv": ["id", "name", "short_name"],
    "fixtures.csv": ["id", "event", "kickoff_time", "team_h", "team_a"],
}

# The odds columns that E0.csv must have. "Avg" = the market average. ">2.5" = over 2.5 goals.
# Only the opening odds. The closing odds (for example AvgCH) come after the FPL deadline.
ODDS_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG",
                "AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5",
                "B365H", "B365D", "B365A", "B365>2.5", "B365<2.5"]

# The fplcache project: the list of all files (one request), and the raw files.
FPLCACHE_TREE = "https://api.github.com/repos/Randdalf/fplcache/git/trees/main?recursive=1"
FPLCACHE_URL = "https://raw.githubusercontent.com/Randdalf/fplcache/main/{path}"
FPLCACHE_SEASONS = SEASONS[:-1]  # not 2026/27, the final test
FPLCACHE_PATH = re.compile(r"cache/(\d+)/(\d+)/(\d+)/(\d{2})(\d{2})\.json\.xz$")
FPLCACHE_TRIES = 8  # go back at most 8 copies (2 days) if the newest copy is too late
DEADLINE = timedelta(minutes=90)  # the deadline is 90 minutes before the first kickoff
# The vaastav commits that changed fixtures.csv (100 for each page), and the file at a commit.
HISTORY_COMMITS = ("https://api.github.com/repos/vaastav/Fantasy-Premier-League/commits"
                   "?path=data/{season}/fixtures.csv&per_page=100&page={page}")
HISTORY_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/{sha}/data/{season}/fixtures.csv"

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/130 Safari/537.36"}
NEXT_DATA = re.compile(r'<script[^>]*id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)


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


def odds_path():
    return os.path.join(RAW, "football_data", CURRENT, TODAY, "E0.csv")


ODDS_DAYS_PER_WEEK = 2  # football-data.co.uk allows at most 2 automated downloads a week


def odds_allowed():
    """True when football-data files can be downloaded today.

    Each day with a download counts as one download. Today is allowed when it already has a
    download, or when fewer than ODDS_DAYS_PER_WEEK days of this week (Monday to Sunday) have one.
    """
    today = date.fromisoformat(TODAY)
    days = set()
    for folder in glob.glob(os.path.join(RAW, "football_data", CURRENT, "*")):
        try:
            day = date.fromisoformat(os.path.basename(folder))
        except ValueError:
            continue
        if day.isocalendar()[:2] == today.isocalendar()[:2] and glob.glob(os.path.join(folder, "*.csv")):
            days.add(day)
    if today in days or len(days) < ODDS_DAYS_PER_WEEK:
        return True
    print(f"football-data: {len(days)} download days this week already (limit {ODDS_DAYS_PER_WEEK}). "
          "Use the saved copy.", flush=True)
    return False


def fetch_odds():
    """Save the football-data odds of the current season, one copy each day."""
    path = odds_path()
    if os.path.exists(path) or not odds_allowed():
        return
    code = CURRENT[2:4] + CURRENT[5:7]  # '2026-27' -> '2627'
    data = get(ODDS_URL.format(code=code))
    header = next(csv.reader([data.decode("utf-8-sig", errors="replace").splitlines()[0]]))
    missing = [c for c in ODDS_COLUMNS if c not in header]
    if missing:
        raise ValueError(f"E0.csv has no columns {missing}")
    save(path, data)
    wait()


def cups_path(season, cup_id):
    folder = os.path.join(season, TODAY) if season == CURRENT else season
    return os.path.join(RAW, "fotmob", "cups", folder, f"{cup_id}.json")


def fetch_cups():
    """Save the FotMob fixture lists of the cups and the European qualifiers.

    The cups: the current season only. The qualifiers: all seasons.
    A season that FotMob does not have (for example, no Conference League
    before 2021/22) is saved as an empty list.
    """
    jobs = [(CURRENT, cup_id, name) for cup_id, name in CUPS.items()]
    jobs += [(season, cup_id, name) for season in SEASONS for cup_id, name in QUALIFIERS.items()]
    for season, cup_id, name in jobs:
        path = cups_path(season, cup_id)
        if os.path.exists(path):
            continue
        want = fotmob_label(season).replace("-", "/")  # '2026/2027'
        props = next_data(get(CUPS_URL.format(id=cup_id, label=fotmob_label(season))))["props"]["pageProps"]
        details = props["details"]
        if details["id"] != cup_id:
            raise ValueError(f"FotMob gave the competition {details['id']}, not {name} ({cup_id})")
        if details["selectedSeason"] == want:
            matches = props["fixtures"]["allMatches"]
        elif cup_id in QUALIFIERS:
            print(f"  {name} {want}: not on FotMob (it shows {details['selectedSeason']}), save an empty list")
            matches = []
        else:
            raise ValueError(f"FotMob gave {details['selectedSeason']}, not {name} {want}")
        if not matches and cup_id in CUPS:
            raise ValueError(f"{name} {want} has no matches")
        save(path, json.dumps(matches).encode("utf-8"))
        wait()


def fplcache_dir(season):
    return os.path.join(RAW, "fplcache", season)


def fplcache_saved(season, gw):
    """The saved file of a gameweek, or None. The name is GW<number>_<date>_<time>.json.xz (UTC)."""
    files = glob.glob(os.path.join(fplcache_dir(season), f"GW{gw:02d}_*.json.xz"))
    return files[0] if files else None


def fplcache_deadlines(season):
    """{gameweek: the deadline} from the vaastav fixtures of the season (check_fplcache checks the real one).

    The current season: the real deadlines of the finished gameweeks, from the newest saved FPL API copy.
    """
    if season == CURRENT:
        files = sorted(glob.glob(os.path.join(RAW, "fpl_api", CURRENT, "*", "bootstrap-static.json")))
        if not files:
            raise FileNotFoundError(f"no FPL API copy for {CURRENT}: run fetch.py first")
        with open(files[-1], encoding="utf-8") as f:
            events = json.load(f)["events"]
        return {int(e["id"]): datetime.fromisoformat(e["deadline_time"].replace("Z", "+00:00"))
                for e in events if e.get("finished")}
    first = {}
    with open(vaastav_path(season, "fixtures.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["event"] and r["kickoff_time"]:
                gw = int(float(r["event"]))
                t = datetime.fromisoformat(r["kickoff_time"].replace("Z", "+00:00"))
                first[gw] = min(first.get(gw, t), t)
    return {gw: t - DEADLINE for gw, t in first.items()}


def fplcache_files():
    """The sorted list of all the copies in fplcache: [(time in UTC, path)]."""
    tree = json.loads(get(FPLCACHE_TREE))
    if tree.get("truncated"):
        raise ValueError("the fplcache file list is not complete")
    out = []
    for item in tree["tree"]:
        m = FPLCACHE_PATH.search(item["path"])
        if m:
            y, mo, d, h, mi = map(int, m.groups())
            out.append((datetime(y, mo, d, h, mi, tzinfo=timezone.utc), item["path"]))
    return sorted(out)


def check_fplcache(data, gw, taken):
    """Return None if the copy is good. Return the reason if it is not (for example, it is too late).

    A good copy has the FPL data, shows gw as the next gameweek, and is before the
    FPL deadline of gw that is in the copy. The kickoff of a match can move later, so
    the deadline from the kickoffs (90 minutes before the first one) can be too late.
    """
    elements, events = data.get("elements"), data.get("events")
    if not elements or not events or "chance_of_playing_next_round" not in elements[0]:
        raise ValueError("the copy has no elements or events")
    next_gw = [e["id"] for e in events if e.get("is_next")]
    if next_gw != [gw]:
        return f"the next gameweek is {next_gw}, not {gw}"
    real = [datetime.fromisoformat(e["deadline_time"].replace("Z", "+00:00")) for e in events if e["id"] == gw]
    if len(real) != 1 or taken >= real[0]:
        return f"the copy is not before the FPL deadline {real}"
    return None


def fetch_fplcache(seasons=FPLCACHE_SEASONS):
    """Save the last copy before the deadline, for each gameweek of the seasons (default: the old seasons)."""
    todo = []
    for season in seasons:
        for gw, deadline in sorted(fplcache_deadlines(season).items()):
            if not fplcache_saved(season, gw):
                todo.append((season, gw, deadline))
    if not todo:
        return
    files = fplcache_files()
    wait()
    first = files[0][0]
    failed = []
    for i, (season, gw, deadline) in enumerate(todo, 1):
        before = [f for f in files if f[0] < deadline]  # strictly before the deadline
        if not before:
            print(f"  fplcache {season} GW{gw}: no copy before the deadline (fplcache starts {first:%Y-%m-%d})")
            continue
        # Take the last copy that passes the checks. Go back to an older copy if the newest is too late.
        found = None
        try:
            for time_, path in before[::-1][:FPLCACHE_TRIES]:
                try:
                    data = get(FPLCACHE_URL.format(path=path))
                    reason = check_fplcache(json.loads(lzma.decompress(data)), gw, time_)
                finally:
                    wait()  # 1 second after each request, also after an error
                if reason is None:
                    found = data
                    break
                print(f"  fplcache {season} GW{gw}: copy {time_:%Y-%m-%d %H:%M} not used: {reason}")
        except Exception as e:
            reason = str(e)
        if found is None:
            failed.append((season, gw))
            print(f"  fplcache {season} GW{gw} failed: {reason}")
            continue
        data = found
        name = f"GW{gw:02d}_{time_:%Y%m%d_%H%M}.json.xz"
        save(os.path.join(fplcache_dir(season), name), data)
        if i % 50 == 0 or i == len(todo):
            print(f"  fplcache {i}/{len(todo)} gameweeks")
    if failed:
        raise ValueError(f"{len(failed)} fplcache copies failed: {failed}")


def history_dir(season):
    return os.path.join(RAW, "vaastav_history", season)


def fetch_fixture_history():
    """Save each old copy of the vaastav fixture list. The name: <commit time>_<commit>.csv (UTC)."""
    for season in SEASONS:
        commits, page = [], 1
        while True:
            batch = json.loads(get(HISTORY_COMMITS.format(season=season, page=page)))
            wait()
            commits += batch
            if len(batch) < 100:
                break
            page += 1
        new = 0
        for c in commits:
            when = datetime.fromisoformat(c["commit"]["committer"]["date"].replace("Z", "+00:00"))
            path = os.path.join(history_dir(season), f"{when:%Y%m%d_%H%M%S}_{c['sha'][:10]}.csv")
            if os.path.exists(path):
                continue
            data = get(HISTORY_URL.format(sha=c["sha"], season=season))
            wait()
            header = data.decode("utf-8").splitlines()[0].split(",") if data else []
            missing = [col for col in VAASTAV_FILES["fixtures.csv"] if col not in header]
            if missing:
                raise ValueError(f"{season} {c['sha'][:10]}: fixtures.csv has no {missing}")
            save(path, data)
            new += 1
        print(f"  vaastav fixture history {season}: {len(commits)} copies, {new} new")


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

    files = sorted(glob.glob(os.path.join(RAW, "football_data", CURRENT, "*", "E0.csv")))
    if files:
        with open(files[-1], newline="", encoding="utf-8-sig", errors="replace") as f:
            rows = [r for r in csv.DictReader(f) if r.get("HomeTeam")]
        print(f"Odds {CURRENT}: {len(rows)} matches ({files[-1].split(os.sep)[-2]})")
    else:
        print(f"Odds {CURRENT}: no data")

    saved = {}
    for season in FPLCACHE_SEASONS:
        try:
            gws = fplcache_deadlines(season)
        except OSError:
            continue
        saved[season] = f"{sum(bool(fplcache_saved(season, gw)) for gw in gws)} of {len(gws)}"
    print(f"FPL news copies (gameweeks saved): {saved}")

    counts = {}
    for season in SEASONS:
        for cup_id in [*CUPS, *QUALIFIERS] if season == CURRENT else QUALIFIERS:
            files = sorted(glob.glob(cups_path(season, cup_id).replace(TODAY, "*")))
            if files:
                with open(files[-1], encoding="utf-8") as f:
                    counts[season] = counts.get(season, 0) + len(json.load(f))
    print(f"Cups and qualifiers (matches): {counts}")


def main():
    parser = argparse.ArgumentParser(description="Download the raw data.")
    parser.add_argument("--limit", type=int, help="download only this number of match pages")
    parser.add_argument("--check", action="store_true", help="count the saved files only")
    parser.add_argument("--fplcache", action="store_true", help="download only the FPL news copies")
    parser.add_argument("--history", action="store_true", help="download only the old fixture lists")
    parser.add_argument("--final", action="store_true",
                        help="with --fplcache: only the finished gameweeks of 2026/27 (the final test)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be 1 or more")

    if args.check:
        check()
        return
    if args.final and not args.fplcache:
        parser.error("--final works only with --fplcache")
    if args.fplcache:
        fetch_fplcache([CURRENT] if args.final else FPLCACHE_SEASONS)
        check()
        return
    if args.history:
        fetch_fixture_history()
        return

    errors = []  # the parts that failed
    try:
        fetch_fpl()
    except Exception as e:
        errors.append("FPL API")
        print(f"FPL API failed: {e}")
    try:
        fetch_odds()
    except Exception as e:
        errors.append("odds")
        print(f"Odds failed: {e}")
    try:
        fetch_cups()
    except Exception as e:
        errors.append("cups")
        print(f"Cups failed: {e}")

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

    try:
        fetch_fplcache()
    except Exception as e:
        errors.append("FPL news copies")
        print(f"FPL news copies failed: {e}")
    try:
        fetch_fixture_history()
    except Exception as e:
        errors.append("old fixture lists")
        print(f"Old fixture lists failed: {e}")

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
