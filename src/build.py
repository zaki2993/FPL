"""Build the tables from the raw data.

Usage:
  python src/build.py

Part 1: the player ID table.
It connects each FPL player to his FotMob player, for each season.
The FPL "code" is the same number as the FotMob "optaId".

Part 2: the match ID table.
It connects each FPL fixture to its FotMob match, for each season.
The join uses the home team and the away team. Each team plays at home
against each other team one time in a season.

Part 3: the player table (the main output).
One row for each FPL player in each fixture. The FPL columns come from
vaastav (the FPL API for 2026/27). The FotMob columns start with "fm_".

Part 4: the odds table.
One row for each FPL fixture, with the opening odds (market average and
Bet365). 2020/21-2025/26 come from the footP project (leagues_raw.csv),
2026/27 from football-data.co.uk (E0.csv). Both have the same source.
The odds are empty when a match has no odds (for example, not played yet).

Part 5: the cup table.
The cup and European matches of the Premier League clubs (for the rest days).
2020/21-2025/26 come from the footP project (other_matches.csv), 2026/27 from
the FotMob fixture lists. Both have the same source. The European qualifiers
come from the FotMob fixture lists for all seasons (the footP file does not
have them). The join uses the FotMob team ID. A cancelled or awarded match,
or a past match that did not finish (postponed), is not used.

Output:
  data/processed/players.csv             the player table, FPL + FotMob
  data/processed/player_ids.csv          the players that connect
                                         (one FPL player can have 2 FotMob IDs)
  data/processed/unmatched_players.csv   the players that do not connect
  data/processed/team_ids.csv            the FPL team ID and the FotMob team ID
  data/processed/match_ids.csv           the FPL fixture ID and the FotMob match ID
  data/processed/odds.csv                the opening odds of each FPL fixture
  data/processed/cups.csv                the cup and European matches of the clubs
"""
import csv
import glob
import gzip
import json
import os
import re
import unicodedata
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")

SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
CURRENT = "2026-27"  # vaastav is behind for this season, so use the FPL API
MANAGER = 5  # FPL element_type of the managers (2024/25 "Assistant Manager" chip)

# The FPL team name -> the FotMob team name.
TEAM_NAMES = {
    "Arsenal": "Arsenal",
    "Aston Villa": "Aston Villa",
    "Bournemouth": "AFC Bournemouth",
    "Brentford": "Brentford",
    "Brighton": "Brighton & Hove Albion",
    "Burnley": "Burnley",
    "Chelsea": "Chelsea",
    "Coventry City": "Coventry City",
    "Crystal Palace": "Crystal Palace",
    "Everton": "Everton",
    "Fulham": "Fulham",
    "Hull City": "Hull City",
    "Ipswich": "Ipswich Town",
    "Ipswich Town": "Ipswich Town",
    "Leeds": "Leeds United",
    "Leicester": "Leicester City",
    "Liverpool": "Liverpool",
    "Luton": "Luton Town",
    "Man City": "Manchester City",
    "Man Utd": "Manchester United",
    "Newcastle": "Newcastle United",
    "Norwich": "Norwich City",
    "Nott'm Forest": "Nottingham Forest",
    "Sheffield Utd": "Sheffield United",
    "Southampton": "Southampton",
    "Spurs": "Tottenham Hotspur",
    "Sunderland": "Sunderland",
    "Watford": "Watford",
    "West Brom": "West Bromwich Albion",
    "West Ham": "West Ham United",
    "Wolves": "Wolverhampton Wanderers",
}
KICKOFF_DIFF = 3600  # seconds. Print a check line if the 2 kickoff times differ by more.

# The odds of the old seasons: the footP project (football-data.co.uk odds, 5 leagues).
def source(path):
    """A file of a cloned project: in data/raw/ if it is there, else in ~/projects/ (the old place).

    The check is for each file, so a part clone in data/raw/ does not hide a full clone in ~/projects/.
    """
    local = os.path.join(RAW, path)
    return local if os.path.isfile(local) else os.path.join(os.path.expanduser("~/projects"), path)


FOOTP = os.path.join("footP", "extend_leagues")
OLD_ODDS = source(os.path.join(FOOTP, "leagues_raw.csv"))
# The football-data team name -> the FPL team name, when they are not the same.
ODDS_NAMES = {
    "Man United": "Man Utd",
    "Tottenham": "Spurs",
    "Sheffield United": "Sheffield Utd",
    "Coventry": "Coventry City",
    "Hull": "Hull City",
}
# The odds columns: our column -> (the footP column, the E0.csv column). Opening odds only.
ODDS = {
    "avg_home": ("avg_open_home_odds", "AvgH"),
    "avg_draw": ("avg_open_draw_odds", "AvgD"),
    "avg_away": ("avg_open_away_odds", "AvgA"),
    "avg_over25": ("avg_open_over25_odds", "Avg>2.5"),
    "avg_under25": ("avg_open_under25_odds", "Avg<2.5"),
    "b365_home": ("b365_open_home_odds", "B365H"),
    "b365_draw": ("b365_open_draw_odds", "B365D"),
    "b365_away": ("b365_open_away_odds", "B365A"),
    "b365_over25": ("b365_open_over25_odds", "B365>2.5"),
    "b365_under25": ("b365_open_under25_odds", "B365<2.5"),
}
ODDS_DAYS = 1  # print a check line if the FPL date and the odds date differ by more

# The cup matches of the old seasons: the footP project (FotMob fixture lists).
OLD_CUPS = source(os.path.join(FOOTP, "other_matches.csv"))
CUPS = {42: "Champions League", 73: "Europa League", 10216: "Conference League",
        132: "FA Cup", 133: "EFL Cup"}  # FotMob ID -> name (the same as in fetch.py)
QUALIFIERS = {10611: "Champions League Qualification", 10613: "Europa League Qualification",
              10615: "Conference League Qualification"}  # all seasons (the same as in fetch.py)
CUPS_START = "2020-07-01"  # the cup matches before this date are not used

POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}  # FPL element_type
# The FPL stats in the player table. Old seasons do not have some of them (empty).
FPL_STATS = [
    "total_points", "minutes", "starts", "goals_scored", "assists", "clean_sheets",
    "goals_conceded", "own_goals", "penalties_saved", "penalties_missed", "yellow_cards",
    "red_cards", "saves", "bonus", "bps", "influence", "creativity", "threat", "ict_index",
    "expected_goals", "expected_assists", "expected_goals_conceded", "defensive_contribution",
    "tackles", "recoveries", "clearances_blocks_interceptions",
    "value", "selected", "transfers_in", "transfers_out", "team_h_score", "team_a_score",
]
# The FotMob stats in the player table: column -> FotMob stat key.
# FotMob does not show a stat that is 0 (for example, no shot = no xG). Thus empty = 0.
FOTMOB_STATS = {
    "fm_minutes": "minutes_played",
    "fm_goals": "goals",
    "fm_assists": "assists",
    "fm_xg": "expected_goals",
    "fm_npxg": "expected_goals_non_penalty",
    "fm_xgot": "expected_goals_on_target_variant",
    "fm_xa": "expected_assists",
    "fm_shots": "total_shots",
    "fm_shots_on_target": "ShotsOnTarget",
    "fm_chances_created": "chances_created",
    "fm_big_chances_created": "big_chance_created_team_title",
    "fm_touches_opp_box": "touches_opp_box",
    "fm_tackles": "matchstats.headers.tackles",
    "fm_interceptions": "interceptions",
    "fm_clearances": "clearances",
    "fm_blocks": "shot_blocks",
    "fm_recoveries": "recoveries",
    "fm_defensive_actions": "defensive_actions",
    "fm_saves": "saves",
    "fm_goals_conceded": "goals_conceded",  # goalkeepers only
    "fm_xgot_faced": "expected_goals_on_target_faced",  # goalkeepers only
}
FM_COLUMNS = ["fm_in_squad", "fm_started", *FOTMOB_STATS, "fm_rating", "fm_yellow", "fm_red"]
MINUTES_DIFF = 5  # print a check line if the FPL and FotMob minutes differ by more


def latest(pattern):
    """The newest file for a pattern. The dated folders sort by date."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    return files[-1]


def read_csv(path):
    return list(csv_rows(path))


def csv_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def fpl_folder():
    """The newest FPL API folder of the current season."""
    return os.path.dirname(latest(os.path.join(RAW, "fpl_api", CURRENT, "*", "element-summary.json.gz")))


def fpl_elements(season):
    """The FPL players of a season (players_raw.csv, or the FPL API for the current season)."""
    if season == CURRENT:
        with open(os.path.join(fpl_folder(), "bootstrap-static.json"), encoding="utf-8") as f:
            return json.load(f)["elements"]
    return read_csv(os.path.join(RAW, "vaastav", season, "players_raw.csv"))


def fpl_history(season):
    """The FPL rows of a season: one row for each player in each fixture.

    The rows come from merged_gw.csv, or from the FPL API for the current season.
    """
    if season == CURRENT:
        with gzip.open(os.path.join(fpl_folder(), "element-summary.json.gz")) as f:
            return [h for p in json.load(f).values() for h in p["history"]]
    return read_csv(os.path.join(RAW, "vaastav", season, "gws", "merged_gw.csv"))


def fpl_players(season):
    """Return {code: player} for the FPL players of a season.

    Each player has: fpl_id, name, minutes (the sum of the season).
    """
    players = fpl_elements(season)
    minutes = {}
    for row in fpl_history(season):
        element = str(row["element"])
        minutes[element] = minutes.get(element, 0) + int(row["minutes"])

    out = {}
    for p in players:
        if int(p["element_type"]) == MANAGER:
            continue
        code = str(p["code"])
        if code in out:
            raise ValueError(f"{season}: FPL code {code} is used by 2 players")
        out[code] = {
            "fpl_id": str(p["id"]),
            "name": f"{p['first_name']} {p['second_name']}",
            "minutes": minutes.get(str(p["id"]), 0),
        }
    return out


def stat(player, key):
    """One stat of a FotMob player, or None if the page does not have it."""
    for group in player.get("stats") or []:
        for item in (group.get("stats") or {}).values():
            if item.get("key") == key:
                return item["stat"].get("value")
    return None


def fotmob_players(season):
    """Return {optaId: {fotmob_id: player}} for the FotMob players of a season.

    One optaId can have 2 FotMob IDs. For example, FotMob gives the ID 0 to
    some young players, and some players have 2 FotMob pages.
    Each player has: name, minutes (the sum of the season).
    """
    paths = sorted(glob.glob(os.path.join(RAW, "fotmob", "matches", season, "*.json.gz")))
    if not paths:
        raise FileNotFoundError(f"no FotMob match pages for {season}")
    out = {}
    for path in paths:
        with gzip.open(path) as f:
            content = json.load(f)["props"]["pageProps"]["content"]
        for p in content["playerStats"].values():
            opta = str(p.get("optaId") or "")
            if not opta:
                raise ValueError(f"{path}: player {p['id']} {p['name']} has no optaId")
            player = out.setdefault(opta, {}).setdefault(str(p["id"]), {"name": p["name"], "minutes": 0})
            player["minutes"] += stat(p, "minutes_played") or 0
    return out


def fold(name):
    """'Yehor Yarmoliuk' -> {'yehor', 'yarmoliuk'}: lower case, no accents."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return {w for w in re.split(r"[^a-z]+", plain) if len(w) >= 3}


def same_name(a, b):
    """True if the 2 names have one word that is the same, or that starts the same."""
    return any(x[:4] == y[:4] for x in fold(a) for y in fold(b))


def write_csv(path, rows, columns):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def player_ids():
    """Make the player ID table and the list of the players that do not connect."""
    matched, unmatched = [], []
    optas = {}  # (season, FotMob ID) -> the optaIds of this FotMob ID
    print("season   FPL  FotMob  connected  FPL only (played)  FotMob only (played)")
    for season in SEASONS:
        fpl = fpl_players(season)
        fotmob = fotmob_players(season)
        both = fpl.keys() & fotmob.keys()
        for code in sorted(both):
            for fotmob_id, p in fotmob[code].items():
                matched.append({"season": season, "code": code,
                                "fpl_id": fpl[code]["fpl_id"], "fotmob_id": fotmob_id,
                                "fpl_name": fpl[code]["name"], "fotmob_name": p["name"],
                                "same_name": same_name(fpl[code]["name"], p["name"])})
        fpl_only = [{"source": "FPL", "code": code, "id": fpl[code]["fpl_id"],
                     "name": fpl[code]["name"], "minutes": fpl[code]["minutes"]}
                    for code in fpl.keys() - fotmob.keys()]
        fotmob_only = [{"source": "FotMob", "code": code, "id": fotmob_id,
                        "name": p["name"], "minutes": p["minutes"]}
                       for code in fotmob.keys() - fpl.keys() for fotmob_id, p in fotmob[code].items()]
        unmatched += [{"season": season, **row} for row in fpl_only + fotmob_only]
        for code, ids in fotmob.items():
            for fotmob_id in ids:
                optas.setdefault((season, fotmob_id), set()).add(code)
        played = lambda rows: sum(1 for r in rows if r["minutes"] > 0)
        print(f"{season}  {len(fpl):4}  {len(fotmob):6}  {len(both):9}  "
              f"{len(fpl_only):8} ({played(fpl_only):4})  {len(fotmob_only):11} ({played(fotmob_only):4})")

    # A FotMob ID must have one optaId only (the ID 0 is for unknown players).
    for (season, fotmob_id), codes in optas.items():
        if len(codes) > 1 and fotmob_id != "0":
            print(f"Check: {season} FotMob ID {fotmob_id} has the codes {sorted(codes)}")
    for r in matched:
        if not r["same_name"]:
            print(f"Check: {r['season']} code {r['code']}: FPL '{r['fpl_name']}', FotMob '{r['fotmob_name']}'")

    unmatched.sort(key=lambda r: (r["season"], r["source"], -r["minutes"]))
    write_csv(os.path.join(OUT, "player_ids.csv"), matched,
              ["season", "code", "fpl_id", "fotmob_id", "fpl_name", "fotmob_name", "same_name"])
    write_csv(os.path.join(OUT, "unmatched_players.csv"), unmatched,
              ["season", "source", "code", "id", "name", "minutes"])
    print(f"Saved {len(matched)} connected players and {len(unmatched)} players that do not connect.")


def fpl_data(season):
    """Return the FPL teams and fixtures of a season: (teams, fixtures).

    teams: {FPL team ID: name}. fixtures: a list of dicts, with the vaastav columns.
    """
    if season == CURRENT:
        folder = fpl_folder()
        with open(os.path.join(folder, "bootstrap-static.json"), encoding="utf-8") as f:
            teams = json.load(f)["teams"]
        with open(os.path.join(folder, "fixtures.json"), encoding="utf-8") as f:
            fixtures = json.load(f)
    else:
        teams = read_csv(os.path.join(RAW, "vaastav", season, "teams.csv"))
        fixtures = read_csv(os.path.join(RAW, "vaastav", season, "fixtures.csv"))
    return {str(t["id"]): t["name"] for t in teams}, fixtures


def fotmob_matches(season):
    """The FotMob matches of a season. A stopped match (cancelled) is not used."""
    path = latest(os.path.join(RAW, "fotmob", "fixtures", f"{season}*.json"))
    with open(path, encoding="utf-8") as f:
        return [m for m in json.load(f) if not m["status"].get("cancelled")]


def fpl_score(fixture):
    """'2 - 1' for a finished FPL fixture, else None."""
    if str(fixture["finished"]) != "True":
        return None
    return f"{int(fixture['team_h_score'])} - {int(fixture['team_a_score'])}"


def kickoff(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def match_ids():
    """Make the team ID table and the match ID table."""
    team_rows, match_rows = [], []
    checks = 0
    print("season  fixtures  connected  finished  same score")
    for season in SEASONS:
        teams, fixtures = fpl_data(season)
        matches = fotmob_matches(season)

        # The team table: FPL team ID -> FotMob team ID.
        fotmob_teams = {}
        for m in matches:
            for side in ("home", "away"):
                fotmob_teams[m[side]["name"]] = m[side]["id"]
        team_ids = {}
        for fpl_id, name in teams.items():
            fotmob_name = TEAM_NAMES.get(name)
            if fotmob_name not in fotmob_teams:
                raise ValueError(f"{season}: FPL team '{name}' has no FotMob team")
            team_ids[fpl_id] = fotmob_teams[fotmob_name]
            team_rows.append({"season": season, "fpl_team": fpl_id, "fotmob_team": fotmob_teams[fotmob_name],
                              "fpl_name": name, "fotmob_name": fotmob_name})
        if len(set(team_ids.values())) != len(teams) or len(fotmob_teams) != len(teams):
            raise ValueError(f"{season}: the FPL teams and the FotMob teams are not the same")

        # The match table: (home team, away team) -> the FotMob match.
        by_teams = {}
        for m in matches:
            key = (m["home"]["id"], m["away"]["id"])
            if key in by_teams:
                raise ValueError(f"{season}: 2 FotMob matches for the teams {key}")
            by_teams[key] = m
        if len(fixtures) != len(by_teams):
            raise ValueError(f"{season}: {len(fixtures)} FPL fixtures, {len(by_teams)} FotMob matches")

        used = set()
        finished = same = 0
        for fx in fixtures:
            key = (team_ids[str(fx["team_h"])], team_ids[str(fx["team_a"])])
            m = by_teams.get(key)
            if m is None or key in used:
                raise ValueError(f"{season}: FPL fixture {fx['id']} has no FotMob match")
            used.add(key)
            score = fpl_score(fx)
            fotmob_score = m["status"].get("scoreStr") if m["status"].get("finished") else None
            if score:
                finished += 1
                if score == fotmob_score:
                    same += 1
                else:
                    checks += 1
                    print(f"Check: {season} fixture {fx['id']}: FPL score {score}, FotMob score {fotmob_score}")
            elif fotmob_score:
                checks += 1
                print(f"Check: {season} fixture {fx['id']}: finished on FotMob, not finished on FPL")
            if fx["kickoff_time"] and abs((kickoff(fx["kickoff_time"]) - kickoff(m["status"]["utcTime"])).total_seconds()) > KICKOFF_DIFF:
                checks += 1
                print(f"Check: {season} fixture {fx['id']}: FPL kickoff {fx['kickoff_time']}, "
                      f"FotMob kickoff {m['status']['utcTime']}")
            match_rows.append({"season": season, "fpl_fixture": str(fx["id"]), "fotmob_match": m["id"],
                               "gw": fx["event"] or "", "home": teams[str(fx["team_h"])],
                               "away": teams[str(fx["team_a"])], "kickoff": fx["kickoff_time"] or "",
                               "finished": bool(score)})
        print(f"{season}  {len(fixtures):8}  {len(used):9}  {finished:8}  {same:10}")

    write_csv(os.path.join(OUT, "team_ids.csv"), team_rows,
              ["season", "fpl_team", "fotmob_team", "fpl_name", "fotmob_name"])
    write_csv(os.path.join(OUT, "match_ids.csv"), match_rows,
              ["season", "fpl_fixture", "fotmob_match", "gw", "home", "away", "kickoff", "finished"])
    print(f"Saved {len(team_rows)} teams and {len(match_rows)} matches. {checks} check lines.")
    return match_rows


def page_stats(season, match_id):
    """Return {optaId: FotMob stats} for the players of one match page, or None if no page.

    A player in the squad who did not play has all stats 0.
    """
    path = os.path.join(RAW, "fotmob", "matches", season, f"{match_id}.json.gz")
    if not os.path.exists(path):
        return None
    with gzip.open(path) as f:
        content = json.load(f)["props"]["pageProps"]["content"]
    # Most starters have no optaId in the lineup. Thus use the FotMob ID (it is never 0 for a starter).
    starters = {str(p["id"]) for side in ("homeTeam", "awayTeam") for p in content["lineup"][side]["starters"]}
    out = {}
    optas = {}  # FotMob ID -> the optaIds on this page (the cards use the FotMob ID)
    for p in content["playerStats"].values():
        opta, fotmob_id = str(p["optaId"]), str(p["id"])
        if opta in out:
            raise ValueError(f"{path}: optaId {opta} is on the page 2 times")
        row = {col: stat(p, key) or 0 for col, key in FOTMOB_STATS.items()}
        rating = stat(p, "rating_title")
        row.update({"fm_in_squad": True, "fm_started": fotmob_id in starters,
                    "fm_rating": rating if rating is not None else "", "fm_yellow": 0, "fm_red": 0})
        out[opta] = row
        optas.setdefault(fotmob_id, []).append(opta)

    # The cards. "YellowRed" is a second yellow card. The first yellow card is a separate event.
    for e in content["matchFacts"]["events"]["events"]:
        if e["type"] != "Card":
            continue
        # The ID 0 is for unknown players. Do not give a card to one of them.
        codes = optas.get(str(e.get("playerId")), []) if str(e.get("playerId")) != "0" else []
        if len(codes) != 1:
            print(f"Check: {season} match {match_id}: card for an unknown player {e.get('nameStr')}")
            continue
        if e["card"] not in ("Yellow", "Red", "YellowRed"):
            raise ValueError(f"{path}: unknown card {e['card']}")
        out[codes[0]]["fm_yellow" if e["card"] == "Yellow" else "fm_red"] += 1
    return out


def player_table(match_rows):
    """Make the player table: the FPL rows with the FotMob stats added."""
    fotmob_match = {(r["season"], r["fpl_fixture"]): r["fotmob_match"] for r in match_rows}
    rows = []
    print("season   rows  duplicates  managers  no page  played, not on page")
    for season in SEASONS:
        teams, fixtures = fpl_data(season)
        fixtures = {str(fx["id"]): fx for fx in fixtures}
        players = {str(p["id"]): p for p in fpl_elements(season)}
        pages = {}
        seen = {}
        duplicates = managers = no_page = not_on_page = 0
        for h in fpl_history(season):
            element, fixture = str(h["element"]), str(h["fixture"])
            key = (element, fixture)
            if key in seen:
                if seen[key] != h:
                    raise ValueError(f"{season}: 2 different rows for player {element}, fixture {fixture}")
                duplicates += 1
                continue
            seen[key] = h
            p = players[element]
            if int(p["element_type"]) == MANAGER:
                managers += 1
                continue

            fx = fixtures[fixture]
            home = str(h["was_home"]) == "True"
            team, opponent = (fx["team_h"], fx["team_a"]) if home else (fx["team_a"], fx["team_h"])
            if str(opponent) != str(h["opponent_team"]):
                raise ValueError(f"{season}: player {element}, fixture {fixture}: the opponent is not the same")
            match_id = fotmob_match[(season, fixture)]
            if match_id not in pages:
                pages[match_id] = page_stats(season, match_id)

            row = {"season": season, "gw": h["round"], "fixture": fixture, "fotmob_match": match_id,
                   "element": element, "code": str(p["code"]),
                   "name": f"{p['first_name']} {p['second_name']}",
                   "position": POSITIONS[int(p["element_type"])],
                   "team": teams[str(team)], "opponent": teams[str(opponent)], "was_home": home,
                   "kickoff_time": h["kickoff_time"]}
            row.update({col: h.get(col, "") for col in FPL_STATS})
            if season == "2022-23" and int(h["round"]) <= 15:
                # FPL added these stats in GW16. Before, they are always 0.
                for col in ("starts", "expected_goals", "expected_assists", "expected_goals_conceded"):
                    row[col] = ""

            page = pages[match_id]
            if page is None:
                # Only the current season can have a missing page (a match of the last 3 days).
                if season != CURRENT:
                    raise FileNotFoundError(f"{season}: no FotMob page for match {match_id}")
                no_page += 1
                row.update({col: "" for col in FM_COLUMNS})
            elif row["code"] in page:
                row.update(page[row["code"]])
            elif int(h["minutes"]) > 0:
                # The player played, but FotMob does not have him. The FotMob stats are not known.
                not_on_page += 1
                row.update({col: "" for col in FM_COLUMNS})
                print(f"Check: {season} fixture {fixture}: {row['name']} played "
                      f"{h['minutes']} min, but is not on the FotMob page")
            else:
                # The player was not in the squad.
                row.update({col: 0 for col in FM_COLUMNS})
                row.update({"fm_in_squad": False, "fm_started": False, "fm_rating": ""})
            rows.append(row)
        print(f"{season}  {sum(r['season'] == season for r in rows):5}  {duplicates:10}  {managers:8}  "
              f"{no_page:7}  {not_on_page:20}")

    # The rows where FPL and FotMob do not agree on the minutes.
    diff = [r for r in rows if r["fm_minutes"] != "" and abs(int(r["minutes"]) - r["fm_minutes"]) > MINUTES_DIFF]
    for r in diff:
        print(f"Check: {r['season']} fixture {r['fixture']}: {r['name']} FPL {r['minutes']} min, "
              f"FotMob {r['fm_minutes']} min")

    rows.sort(key=lambda r: (r["season"], r["kickoff_time"], int(r["fixture"]), int(r["element"])))
    columns = ["season", "gw", "fixture", "fotmob_match", "element", "code", "name", "position",
               "team", "opponent", "was_home", "kickoff_time", *FPL_STATS, *FM_COLUMNS]
    write_csv(os.path.join(OUT, "players.csv"), rows, columns)
    print(f"Saved {len(rows)} rows. {len(diff)} rows have a minutes difference of more than {MINUTES_DIFF}.")


def odds_team(season, name):
    """The FotMob team name of a football-data team name."""
    fotmob_name = TEAM_NAMES.get(ODDS_NAMES.get(name, name))
    if fotmob_name is None:
        raise ValueError(f"{season}: the odds team '{name}' is not in TEAM_NAMES")
    return fotmob_name


def odds_rows(season):
    """The odds of a season: {(home, away) FotMob names: row}.

    A row has the date (YYYY-MM-DD), the score ('2 - 1') and the ODDS columns.
    """
    if season == CURRENT:
        path = latest(os.path.join(RAW, "football_data", CURRENT, "*", "E0.csv"))
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
            raw = [r for r in csv.DictReader(f) if r.get("HomeTeam")]  # skip the empty rows
        rows = [{"home": r["HomeTeam"].strip(), "away": r["AwayTeam"].strip(),
                 "date": datetime.strptime(r["Date"], "%d/%m/%Y").date().isoformat(),
                 "score": f"{int(r['FTHG'])} - {int(r['FTAG'])}",
                 **{col: r[fd].strip() for col, (_, fd) in ODDS.items()}} for r in raw]
    else:
        old_season = season.replace("-", "/")  # '2020-21' -> '2020/21'
        rows = [{"home": r["home_team_name"], "away": r["away_team_name"], "date": r["date_time"][:10],
                 "score": f"{int(r['home_score'])} - {int(r['away_score'])}",
                 **{col: "" if r[old] == "NULL" else r[old] for col, (old, _) in ODDS.items()}}
                for r in csv_rows(OLD_ODDS) if r["league"] == "PremierLeague" and r["season"] == old_season]

    out = {}
    for r in rows:
        key = (odds_team(season, r["home"]), odds_team(season, r["away"]))
        if key in out:
            raise ValueError(f"{season}: 2 odds rows for {key}")
        for col in ODDS:
            if r[col] and not float(r[col]) > 1:
                raise ValueError(f"{season} {key}: the odds {col} = {r[col]} is not more than 1")
        out[key] = r
    return out


def odds_table():
    """Make the odds table: one row for each FPL fixture, with the opening odds."""
    rows = []
    checks = 0
    print("season  fixtures  with odds  finished, no odds")
    for season in SEASONS:
        teams, fixtures = fpl_data(season)
        odds = odds_rows(season)
        used = set()
        no_odds = 0
        for fx in fixtures:
            home, away = teams[str(fx["team_h"])], teams[str(fx["team_a"])]
            key = (TEAM_NAMES[home], TEAM_NAMES[away])
            o = odds.get(key)
            score = fpl_score(fx)
            row = {"season": season, "fpl_fixture": str(fx["id"]), "gw": fx["event"] or "",
                   "home": home, "away": away, "kickoff": fx["kickoff_time"] or ""}
            row.update({col: o[col] if o else "" for col in ODDS})
            if score and not row["avg_home"]:
                no_odds += 1
                checks += 1
                print(f"Check: {season} fixture {fx['id']} {home} v {away}: finished, but no odds")
            if o is not None:
                used.add(key)
                if score and score != o["score"]:
                    checks += 1
                    print(f"Check: {season} fixture {fx['id']}: FPL score {score}, odds score {o['score']}")
                if fx["kickoff_time"]:
                    days = abs((kickoff(fx["kickoff_time"]).date() - datetime.fromisoformat(o["date"]).date()).days)
                    if days > ODDS_DAYS:
                        checks += 1
                        print(f"Check: {season} fixture {fx['id']}: FPL date {fx['kickoff_time'][:10]}, "
                              f"odds date {o['date']}")
            rows.append(row)
        extra = odds.keys() - used
        if extra:
            raise ValueError(f"{season}: the odds matches {sorted(extra)} have no FPL fixture")
        with_odds = sum(1 for r in rows if r["season"] == season and r["avg_home"])
        print(f"{season}  {len(fixtures):8}  {with_odds:9}  {no_odds:17}")

    # The empty odds cells of each column, for each season.
    for col in ODDS:
        empty = {s: sum(1 for r in rows if r["season"] == s and r[col] == "") for s in SEASONS}
        print(f"  {col:13} empty: {empty}")

    write_csv(os.path.join(OUT, "odds.csv"), rows,
              ["season", "fpl_fixture", "gw", "home", "away", "kickoff", *ODDS])
    print(f"Saved {len(rows)} fixtures. {checks} check lines.")


def cup_rows():
    """All cup matches: {FotMob match ID: row}. The current season replaces the old file."""
    out = {}
    for r in csv_rows(OLD_CUPS):
        out[r["fotmob_match_id"]] = {
            "match_id": r["fotmob_match_id"], "competition": r["competition"],
            "kickoff": r["utc_time"], "home_team": r["home_fotmob_id"], "away_team": r["away_fotmob_id"],
            "home": r["home_fotmob_name"], "away": r["away_fotmob_name"],
            "finished": r["finished"] == "1", "played": r["cancelled"] == "0" and r["awarded"] == "0"}
    jobs = [(CURRENT, cup_id, name) for cup_id, name in CUPS.items()]
    jobs += [(season, cup_id, name) for season in SEASONS for cup_id, name in QUALIFIERS.items()]
    for season, cup_id, name in jobs:
        folder = os.path.join(season, "*") if season == CURRENT else season
        with open(latest(os.path.join(RAW, "fotmob", "cups", folder, f"{cup_id}.json")), encoding="utf-8") as f:
            matches = json.load(f)
        for m in matches:
            status = m["status"]
            out[str(m["id"])] = {
                "match_id": str(m["id"]), "competition": name, "kickoff": status.get("utcTime") or "",
                "home_team": str(m["home"]["id"]), "away_team": str(m["away"]["id"]),
                "home": m["home"]["name"], "away": m["away"]["name"],
                "finished": bool(status.get("finished")),
                "played": not status.get("cancelled") and not status.get("awarded")}
    return out


def cup_table():
    """Make the cup table: the cup matches of the Premier League clubs."""
    clubs = {r["fotmob_team"] for r in read_csv(os.path.join(OUT, "team_ids.csv"))}
    now = datetime.now(timezone.utc)
    rows = []
    for r in cup_rows().values():
        if not (r["home_team"] in clubs or r["away_team"] in clubs):
            continue
        if not r["played"] or not r["kickoff"] or r["kickoff"] < CUPS_START:
            continue
        del r["played"]
        start = kickoff(r["kickoff"])
        if not r["finished"] and start < now:
            continue  # postponed: the match moves to a new date (a new row)
        # One time format: '2026-08-21T19:00:00Z' (the old file has '2026-08-21T19:00Z').
        r["kickoff"] = start.strftime("%Y-%m-%dT%H:%M:%SZ")
        rows.append(r)
    rows.sort(key=lambda r: (r["kickoff"], r["match_id"]))

    counts = {}
    for r in rows:
        year = r["kickoff"][:4]
        counts.setdefault(r["competition"], {}).setdefault(year, 0)
        counts[r["competition"]][year] += 1
    print("cup matches of the Premier League clubs, for each year:")
    for name, years in sorted(counts.items()):
        print(f"  {name:22} {years}")
    later = sum(1 for r in rows if not r["finished"])
    write_csv(os.path.join(OUT, "cups.csv"), rows,
              ["match_id", "competition", "kickoff", "home_team", "away_team", "home", "away", "finished"])
    print(f"Saved {len(rows)} cup matches ({later} not played yet).")


if __name__ == "__main__":
    player_ids()
    player_table(match_ids())
    odds_table()
    cup_table()
