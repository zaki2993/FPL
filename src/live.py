"""Build live FPL predictions and the best squad for the coming gameweeks.

Usage:
  .venv/bin/python src/live.py                        refresh current-season data, predict, optimize
  .venv/bin/python src/live.py --no-fetch             use saved raw files, rebuild tables, predict
  .venv/bin/python src/live.py --no-build             use saved processed tables, predict only
  .venv/bin/python src/live.py --snapshot 2026-11-20  replay a saved FPL snapshot folder. It writes to
                                                      data/processed/live_replay/ and never changes docs/
                                                      (not the files, not history/, not track.json).
                                                      A replay uses every file saved before the deadline (newer FotMob
                                                      pages, cup lists and odds too), so it can know more than a live
                                                      run knew on that day.
  .venv/bin/python src/live.py --out-dir DIR          a dry run: write predictions.csv and team.json in DIR and
                                                      leave docs/ (and the track record) alone. DIR must be
                                                      outside docs/.
  .venv/bin/python src/live.py --horizon 5            predict this many upcoming gameweeks (default 5)

Output:
  docs/predictions.csv   one row for each FPL player with pred_0..pred_{H-1} and start_0 (the % chance to start
                         the first match of the next gameweek, empty when the player has no match)
  docs/team.json         best legal 15-player squad for the next gameweek
  docs/history/          one copy of team.json for each gameweek (live runs only)
  docs/track.json        predicted and real points of each saved team, after its gameweek ends
"""
import argparse
import csv
import glob
import json
import lzma
import os
import re
import shlex
import shutil
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import build
import features
import fetch
import fplcache_features
import model
import next_features
import next_model
import optimize

ROOT = Path(model.ROOT)
DOCS = ROOT / "docs"
PREDICTIONS_CSV = DOCS / "predictions.csv"
TEAM_JSON = DOCS / "team.json"
HISTORY_DIR = DOCS / "history"  # one copy of team.json for each gameweek
TRACK_JSON = DOCS / "track.json"  # predicted and real points of each saved team
REPLAY_DIR = ROOT / "data" / "processed" / "live_replay"  # a replay (--snapshot) writes here, never to docs/
MAX_LIVE_SNAPSHOT_AGE_H = 3  # a live run refuses an older FPL snapshot: the deadline in it may be out of date
PLAYER_DOWNLOAD_MARGIN = timedelta(minutes=45)  # without bootstrap-static.json, assume the player download took this long

POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
BUDGET = 100.0
DEFAULT_HORIZON = 5
UPCOMING_ODDS_URL = "https://www.football-data.co.uk/fixtures.csv"
SUSP_UNTIL_RE = re.compile(r"Suspended\s+until\s+(\d{1,2})\s+([A-Za-z]{3})", re.IGNORECASE)
STAMP_RE = re.compile(r"_(\d{8}T\d{6}Z)\.(?:json|csv)$")
DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ORDERS = {
    "fc_pen_order": "penalties_order",
    "fc_fk_order": "direct_freekicks_order",
    "fc_corner_order": "corners_and_indirect_freekicks_order",
}


def _file_timestamp(path):
    """Return UTC capture timestamp from filename stamp, or mtime capped by the YYYY-MM-DD folder."""
    base = os.path.basename(path)
    m = STAMP_RE.search(base)
    if m:
        return datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    mtime = datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc)
    parent = os.path.basename(os.path.dirname(path))
    if DATE_DIR_RE.match(parent):
        folder_end = datetime.strptime(parent, "%Y-%m-%d").replace(
            hour=23, minute=59, second=59, tzinfo=timezone.utc
        )
        return min(mtime, folder_end)
    return mtime


def _complete_fpl_folders():
    """Return sorted saved FPL API folders that contain a complete snapshot."""
    pattern = os.path.join(build.RAW, "fpl_api", build.CURRENT, "*", "element-summary.json.gz")
    out = []
    for path in sorted(glob.glob(pattern)):
        folder = Path(path).parent
        if (folder / "bootstrap-static.json").exists() and (folder / "fixtures.json").exists():
            out.append(folder)
    return out


def _paired_snapshots_in_folder(folder):
    """Return sorted [(captured_dt, boot_path, fix_path)] of matched pairs inside `folder`.

    Stamped pairs take precedence over plain unstamped files in the same folder.
    """
    stamped = []
    for boot_path in folder.glob("bootstrap-static_*.json"):
        m = STAMP_RE.search(boot_path.name)
        if not m:
            continue
        fix_path = folder / f"fixtures_{m.group(1)}.json"
        if fix_path.exists():
            stamped.append((_file_timestamp(str(boot_path)), boot_path, fix_path))
    if stamped:
        stamped.sort(key=lambda item: item[0])
        return stamped
    boot_plain = folder / "bootstrap-static.json"
    fix_plain = folder / "fixtures.json"
    if boot_plain.exists() and fix_plain.exists():
        # Plain files must come from the same capture window (reject interrupted + later retry pairs).
        if abs(os.path.getmtime(boot_plain) - os.path.getmtime(fix_plain)) <= 120.0:
            ts = max(_file_timestamp(str(boot_plain)), _file_timestamp(str(fix_plain)))
            return [(ts, boot_plain, fix_plain)]
    return []


def fetch_fresh_fpl_snapshot():
    """Download both bootstrap-static and fixtures into memory, then save them as one stamped pair."""
    payloads = {}
    for prefix, endpoint in (("bootstrap-static", "bootstrap-static/"), ("fixtures", "fixtures/")):
        try:
            data = fetch.get(fetch.FPL_URL.format(path=endpoint))
            json.loads(data)
            payloads[prefix] = data
        finally:
            fetch.wait()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    today_dir = Path(build.RAW) / "fpl_api" / build.CURRENT / fetch.TODAY
    for prefix, data in payloads.items():
        fetch.save(str(today_dir / f"{prefix}_{stamp}.json"), data)


def fetch_upcoming_odds():
    """Save football-data upcoming fixture odds to a timestamped raw file (one copy each day)."""
    today_dir = os.path.join(build.RAW, "football_data", build.CURRENT, fetch.TODAY)
    if glob.glob(os.path.join(today_dir, "fixtures_*.csv")) or not fetch.odds_allowed():
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(today_dir, f"fixtures_{stamp}.csv")
    try:
        data = fetch.get(UPCOMING_ODDS_URL)
        header = next(csv.reader([data.decode("utf-8-sig", errors="replace").splitlines()[0]]))
        if "Div" not in header or "HomeTeam" not in header:
            raise ValueError("upcoming fixtures.csv is missing Div or HomeTeam")
        fetch.save(path, data)
    finally:
        fetch.wait()


def _fit_fd_market_row(row):
    """Parse one football-data CSV row into (features.market tuple, Dixon-Coles dict)."""
    def get_probs(keys):
        for prefix in ("Avg", "B365"):
            vals = [features.num(row.get(f"{prefix}{k}")) for k in keys]
            p = features.power_probs(vals)
            if p is not None:
                return p
        return None

    mkt_row = {
        f"{src}_{name}": (row.get(f"{pre}{col}") or "").strip()
        for src, pre in (("avg", "Avg"), ("b365", "B365"))
        for name, col in (("home", "H"), ("draw", "D"), ("away", "A"), ("over25", ">2.5"), ("under25", "<2.5"))
    }
    mk = features.market(mkt_row)
    hda = get_probs(("H", "D", "A"))
    over = get_probs((">2.5", "<2.5"))
    ah_line = features.num(row.get("AHh"))
    ah_probs = get_probs(("AHH", "AHA"))
    ah_prob = ah_probs[0] if ah_probs is not None else None
    dc = next_features._fit_dc_market(hda, over, ah_line, ah_prob)
    return mk, dc


def load_upcoming_market_odds(dl_0):
    """Load newest football-data upcoming odds file captured strictly before `dl_0`."""
    files = glob.glob(os.path.join(build.RAW, "football_data", build.CURRENT, "*", "fixtures*.csv"))
    eligible = []
    for path in files:
        captured = _file_timestamp(path)
        if captured < dl_0:
            eligible.append((captured, path))
    if not eligible:
        return {}
    eligible.sort()
    _, chosen = eligible[-1]

    out = {}
    with open(chosen, newline="", encoding="utf-8-sig", errors="replace") as f:
        for r in csv.DictReader(f):
            if r.get("Div") != "E0" or not r.get("HomeTeam") or not r.get("AwayTeam"):
                continue
            try:
                match_date = datetime.strptime(r["Date"].strip(), "%d/%m/%Y").date()
                home_fm = build.odds_team(build.CURRENT, r["HomeTeam"].strip())
                away_fm = build.odds_team(build.CURRENT, r["AwayTeam"].strip())
            except ValueError as exc:
                print(f"Warning: skip upcoming odds row ({exc})", flush=True)
                continue
            mk, dc = _fit_fd_market_row(r)
            out[(home_fm, away_fm)] = (match_date, mk, dc)
    return out


def load_current_season_e0_market(dl_0):
    """Load opening market & Dixon-Coles fits for played 2026-27 matches from E0.csv captured before `dl_0`."""
    files = glob.glob(os.path.join(build.RAW, "football_data", build.CURRENT, "*", "E0.csv"))
    eligible = [(_file_timestamp(p), p) for p in files if _file_timestamp(p) < dl_0]
    if not eligible:
        return {}
    eligible.sort()
    _, chosen = eligible[-1]
    out = {}
    with open(chosen, newline="", encoding="utf-8-sig", errors="replace") as f:
        for r in csv.DictReader(f):
            if not r.get("HomeTeam") or not r.get("AwayTeam"):
                continue
            try:
                home_fm = build.odds_team(build.CURRENT, r["HomeTeam"].strip())
                away_fm = build.odds_team(build.CURRENT, r["AwayTeam"].strip())
            except ValueError:
                continue
            mk, dc = _fit_fd_market_row(r)
            out[(home_fm, away_fm)] = (mk, dc)
    return out


def refresh_current_season():
    """Download new raw files for the current season only."""
    print("Step 1/4: download current-season raw data", flush=True)
    try:
        fetch.fetch_fpl()
    except Exception as exc:
        existing = _complete_fpl_folders()
        if not existing:
            raise
        print(
            f"Warning: FPL API download failed ({exc}). Use latest complete snapshot {existing[-1].name}.",
            flush=True,
        )
        fetch.wait()

    # Always capture a fresh timestamped paired bootstrap-static + fixtures snapshot for intraday news updates.
    try:
        fetch_fresh_fpl_snapshot()
    except Exception as exc:
        print(f"Warning: fresh live FPL snapshot failed ({exc}). Use saved snapshot.", flush=True)

    for label, fn in (
        ("odds", fetch.fetch_odds),
        ("upcoming odds", fetch_upcoming_odds),
        ("cups", fetch.fetch_cups),
    ):
        try:
            fn()
        except Exception as exc:
            print(f"Warning: {label} download failed ({exc}). Use the latest saved copy.", flush=True)
            fetch.wait()

    try:
        matches = fetch.fetch_fixtures(build.CURRENT)
        done = fetch.ready(matches)
        missing = [m["id"] for m in done if not os.path.exists(fetch.match_path(build.CURRENT, m["id"]))]
        print(f"FotMob {build.CURRENT}: {len(done)} matches ready, {len(missing)} to download", flush=True)
        errors_in_row = 0
        for i, mid in enumerate(missing, 1):
            try:
                fetch.fetch_match(build.CURRENT, mid)
                errors_in_row = 0
            except Exception as exc:
                errors_in_row += 1
                print(f"  Warning: FotMob match {mid} failed ({exc})", flush=True)
                if errors_in_row == fetch.MAX_ERRORS:
                    print("  Too many FotMob errors in a row. Stop FotMob download.", flush=True)
                    break
            if i % 25 == 0 or i == len(missing):
                print(f"  {i}/{len(missing)} match pages", flush=True)
            fetch.wait()
    except Exception as exc:
        print(f"Warning: FotMob fixture list failed ({exc}). Use the latest saved copy.", flush=True)


def rebuild_processed():
    """Rebuild processed CSV tables from the saved raw files."""
    print("Step 2/4: rebuild processed tables", flush=True)
    build.player_ids()
    build.player_table(build.match_ids())
    build.odds_table()
    build.cup_table()


def load_live_snapshot(snapshot=None):
    """Read a matched (bootstrap-static, fixtures) pair from the chosen or newest saved folder."""
    base_dir = Path(build.RAW) / "fpl_api" / build.CURRENT
    if snapshot:
        folder = base_dir / snapshot
        if not folder.is_dir():
            raise FileNotFoundError(f"Snapshot folder does not exist: {folder}")
        pairs = _paired_snapshots_in_folder(folder)
        if not pairs:
            raise FileNotFoundError(f"Snapshot folder {folder} has no matched bootstrap-static and fixtures pair")
        snap_dt, boot_path, fix_path = pairs[-1]
        data_date = folder.name
    else:
        all_pairs = []
        if base_dir.is_dir():
            for folder in sorted(p for p in base_dir.iterdir() if p.is_dir()):
                for ts, boot_p, fix_p in _paired_snapshots_in_folder(folder):
                    all_pairs.append((ts, folder.name, boot_p, fix_p))
        if not all_pairs:
            raise FileNotFoundError("No matched FPL API bootstrap-static and fixtures snapshot found.")
        all_pairs.sort(key=lambda item: item[0])
        snap_dt, data_date, boot_path, fix_path = all_pairs[-1]

    with open(boot_path, encoding="utf-8") as f:
        bootstrap = json.load(f)
    with open(fix_path, encoding="utf-8") as f:
        fixtures = json.load(f)
    return bootstrap, fixtures, data_date, snap_dt


def players_download_start(folder):
    """When the download of the daily FPL player file began.

    fetch_fpl() saves bootstrap-static.json first, then asks for each of the players one by one (about 20 minutes),
    then saves the player file. A match that ended after the download began can be partial in the file.
    """
    saved = datetime.fromtimestamp(os.path.getmtime(os.path.join(folder, "element-summary.json.gz")), tz=timezone.utc)
    first = os.path.join(folder, "bootstrap-static.json")
    if os.path.exists(first):
        return min(saved, datetime.fromtimestamp(os.path.getmtime(first), tz=timezone.utc))
    return saved - PLAYER_DOWNLOAD_MARGIN


def check_live_snapshot(snap_dt, replay):
    """Stop a live run that has only an old FPL snapshot. A deadline can move, so a live run must see a fresh one."""
    if replay:
        return
    age_h = (datetime.now(timezone.utc) - snap_dt).total_seconds() / 3600.0
    if age_h > MAX_LIVE_SNAPSHOT_AGE_H:
        raise SystemExit(
            f"The newest FPL snapshot is {age_h:.1f} h old, so the deadline in it may be out of date. "
            "Run again with the download on (no --no-fetch, no --no-build), or use --snapshot for a replay."
        )


def select_target_gameweeks(events, horizon, snap_dt):
    """Return the first gameweek strictly after `snap_dt` and up to `horizon` target events."""
    by_id = {int(e["id"]): e for e in events}
    next_events = [
        e for e in events
        if e.get("is_next") and build.kickoff(e["deadline_time"]) > snap_dt
    ]
    if next_events:
        first_gw = int(next_events[0]["id"])
    else:
        upcoming = [
            int(e["id"]) for e in events
            if not e.get("finished") and build.kickoff(e["deadline_time"]) > snap_dt
        ]
        if not upcoming:
            return None, []
        first_gw = min(upcoming)
    gws = [g for g in range(first_gw, first_gw + horizon) if g in by_id]
    return first_gw, [by_id[g] for g in gws]


def parse_return_date(text, ref_dt, pattern):
    """Parse 'DD Mon' return date closest to `ref_dt` within [-60, +300] days."""
    match = pattern.search(text or "")
    if not match:
        return pd.NaT
    day = int(match.group(1))
    mon = next_features.MONTHS.get(match.group(2).lower())
    if not mon:
        return pd.NaT
    best = None
    best_dist = 1e9
    for yr in (ref_dt.year - 1, ref_dt.year, ref_dt.year + 1):
        try:
            cand = datetime(yr, mon, day, 12, 0, tzinfo=timezone.utc)
        except ValueError:
            continue
        diff = (cand - ref_dt).total_seconds() / 86400.0
        if -60.0 <= diff <= 300.0 and abs(diff) < best_dist:
            best_dist = abs(diff)
            best = cand
    return pd.Timestamp(best) if best is not None else pd.NaT


def parse_element_news(elem, ref_dt):
    """Extract news intelligence fields matching next_features.py."""
    txt = (elem.get("news") or "").strip()
    low = txt.lower()
    low_no_exp = next_features.EXP_BACK_RE.sub("", low)
    exp_back = parse_return_date(txt, ref_dt, next_features.EXP_BACK_RE)
    susp_until = parse_return_date(txt, ref_dt, SUSP_UNTIL_RE)
    return {
        "fc_news_has_text": 1.0 if txt else 0.0,
        "fc_news_loan_out": 1.0 if any(
            w in low for w in ("loan", "permanently", "left the club", "contract", "transferred")
        ) else 0.0,
        "fc_news_suspended": 1.0 if "suspend" in low else 0.0,
        "fc_news_illness_knock": 1.0 if any(
            w in low_no_exp for w in ("illness", "knock", "personal", "virus", "cold", "flu", "lack of match")
        ) else 0.0,
        "fc_news_muscle_joint": 1.0 if any(
            w in low_no_exp for w in (
                "hamstring", "calf", "thigh", "groin", "muscle", "knee", "ankle",
                "foot", "hip", "back injury", "lower back", "shoulder", "acl", "achilles", "surgery",
            )
        ) else 0.0,
        "fc_expected_back_dt": exp_back,
        "return_dt": exp_back if pd.notna(exp_back) else susp_until,
    }


def _opt_float(val, scale=1.0):
    if val is None or val == "":
        return np.nan
    try:
        return float(val) * scale
    except (TypeError, ValueError):
        return np.nan


def _load_current_season_history_news(gw_deadlines):
    """Load pre-deadline fc_chance for played 2026-27 gameweeks from fplcache, saved FPL snapshots, or AIrsenal."""
    chance_map = {}  # {(gw_int, code_int): float}

    # 1. Preferred: pre-deadline fplcache copies for 2026-27 (exact same 3-day rule as training).
    fc_dir = ROOT / "data" / "raw" / "fplcache" / build.CURRENT
    if fc_dir.is_dir():
        for path in sorted(fc_dir.glob("GW*.json.xz")):
            m = fplcache_features.FILE.search(path.name)
            if not m:
                continue
            gw = int(m.group(1))
            dl = gw_deadlines.get(gw)
            if dl is None:
                continue
            taken = datetime.strptime(m.group(2), "%Y%m%d_%H%M").replace(tzinfo=timezone.utc)
            if taken >= dl or (dl - taken) > fplcache_features.MAX_AGE:
                continue
            with lzma.open(path) as f:
                snap = json.load(f)
            next_gws = [int(e["id"]) for e in snap.get("events", []) if e.get("is_next")]
            if next_gws and next_gws != [gw]:
                continue
            real = [build.kickoff(e["deadline_time"]) for e in snap.get("events", []) if int(e["id"]) == gw]
            if len(real) == 1 and (taken >= real[0] or (real[0] - taken) > fplcache_features.MAX_AGE):
                continue
            for e in snap.get("elements", []):
                ch = e.get("chance_of_playing_next_round")
                st = e.get("status")
                val = float(ch) if ch is not None else (100.0 if st == "a" else np.nan)
                if np.isfinite(val):
                    chance_map[(gw, int(e["code"]))] = val

    # 2. Supplement uncovered GWs from saved fpl_api/2026-27/*/bootstrap-static*.json matching is_next == gw.
    snap_paths = sorted(
        glob.glob(os.path.join(build.RAW, "fpl_api", build.CURRENT, "*", "bootstrap-static*.json")),
        key=_file_timestamp,
    )
    if snap_paths:
        stamped = [(_file_timestamp(p), p) for p in snap_paths]
        covered_gws = {gw for gw, _ in chance_map}
        for gw, dl in sorted(gw_deadlines.items()):
            if gw in covered_gws:
                continue
            elig = [(t, p) for t, p in stamped if t < dl and (dl - t) <= fplcache_features.MAX_AGE]
            for _, path in reversed(elig):
                with open(path, encoding="utf-8") as f:
                    snap = json.load(f)
                next_gws = [int(e["id"]) for e in snap.get("events", []) if e.get("is_next")]
                if next_gws != [gw]:
                    continue
                for e in snap.get("elements", []):
                    ch = e.get("chance_of_playing_next_round")
                    st = e.get("status")
                    val = float(ch) if ch is not None else (100.0 if st == "a" else np.nan)
                    if np.isfinite(val):
                        chance_map[(gw, int(e["code"]))] = val
                break

    # 3. Supplement remaining uncovered GWs from AIrsenal daily history if present on disk.
    try:
        air_copies = features.news_copies()
    except FileNotFoundError:
        air_copies = {}
    if air_copies:
        for (season, code_str), _ in air_copies.items():
            if season != build.CURRENT:
                continue
            code_int = int(code_str)
            for gw, dl in gw_deadlines.items():
                if (gw, code_int) in chance_map:
                    continue
                val = features.news_chance(air_copies, build.CURRENT, code_str, dl)
                if val is not None:
                    chance_map[(gw, code_int)] = float(val)

    return chance_map


def load_historical_state(dl_0, bootstrap_events, finished_ids=None, players_started_at=None):
    """Replay historical league, Elo, TeamStrength, and player stats up to `dl_0`.

    finished_ids: the FPL fixture ids that are finished at the snapshot (None: do not check).
    players_started_at: when the download of the daily FPL player file began (None: do not check).
    A current-season row is history only if its match is finished at the snapshot and ended before that.
    """
    players = build.read_csv(os.path.join(build.OUT, "players.csv"))
    for r in players:
        r["team"] = build.TEAM_NAMES[r["team"]]
        r["opponent"] = build.TEAM_NAMES[r["opponent"]]
        r["start"] = build.kickoff(r["kickoff_time"])
        r["points"] = features.adjusted_points(r)

    all_fixtures = [
        {
            "season": r["season"],
            "fixture": r["fpl_fixture"],
            "gw": r["gw"],
            "home": build.TEAM_NAMES[r["home"]],
            "away": build.TEAM_NAMES[r["away"]],
            "kickoff": build.kickoff(r["kickoff"]) if r["kickoff"] else None,
        }
        for r in build.read_csv(os.path.join(build.OUT, "match_ids.csv"))
    ]
    fixtures_with_time = [f for f in all_fixtures if f["kickoff"]]
    e0_market = load_current_season_e0_market(dl_0)
    real_cur_deadlines = {
        int(e["id"]): build.kickoff(e["deadline_time"])
        for e in bootstrap_events
        if e.get("deadline_time")
    }

    team_sums = defaultdict(lambda: [0.0, 0.0])
    owners = defaultdict(dict)
    prices = defaultdict(dict)
    for r in players:
        s = team_sums[(r["season"], r["fixture"], r["team"])]
        s[0] += features.fm(r, "fm_xg")
        s[1] += features.fm(r, "fm_xa")
        owners[(r["season"], r["gw"])].setdefault(r["element"], int(r["selected"]))
        prices[(r["season"], r["code"])].setdefault(int(r["gw"]), int(r["value"]) / 10.0)

    managers, high = {}, {}
    for season, gw in sorted(owners, key=lambda k: (k[0], int(k[1]))):
        high[season] = max(sum(owners[(season, gw)].values()) / features.SQUAD_SIZE, high.get(season, 0.0))
        managers[(season, gw)] = high[season]

    matches = features.league_matches()
    championship = features.second_matches()
    teams = features.league_teams(matches + fixtures_with_time)
    divisions = defaultdict(dict)
    for m in championship + matches:
        divisions[m["season"]][m["home"]] = divisions[m["season"]][m["away"]] = m["div"]
    for s in build.SEASONS:
        for t in teams[s]:
            divisions[s][t] = 1

    league = features.League(teams)
    pyramid = features.PyramidElo(divisions)
    strength = features.TeamStrength(matches, teams)
    cup_events = features.cup_schedule(fixtures_with_time)

    # Replay all matches that finished before dl_0, recording causal best_attack for 2026-27 played GWs.
    queue = sorted(
        [(m["kickoff"] + features.MATCH, 0, i) for i, m in enumerate(matches)]
        + [(m["kickoff"] + features.MATCH, 1, i) for i, m in enumerate(championship)]
        + [(r["start"] + features.MATCH, 2, i) for i, r in enumerate(players)]
    )
    history = defaultdict(list)

    played_cur_by_gw = defaultdict(list)
    for f in fixtures_with_time:
        if f["season"] == build.CURRENT and f["gw"] and f["kickoff"] + features.MATCH <= dl_0:
            played_cur_by_gw[int(f["gw"])].append(f)

    cur_attack = {}
    missing_fotmob_fixtures = set()
    q_idx = 0

    def usable(row):
        if finished_ids is not None and int(row["fixture"]) not in finished_ids:
            return False
        return players_started_at is None or row["start"] + features.MATCH <= players_started_at

    def advance_to(cutoff):
        nonlocal q_idx
        while q_idx < len(queue) and queue[q_idx][0] <= cutoff:
            _, kind, idx = queue[q_idx]
            if kind == 0:
                league.add(matches[idx])
                pyramid.add(matches[idx])
            elif kind == 1:
                pyramid.add(championship[idx])
            elif players[idx]["season"] == build.CURRENT and not usable(players[idx]):
                pass  # not history yet: not finished at the snapshot, or the player file began to download before it ended
            elif players[idx]["fm_minutes"] != "":
                history[players[idx]["code"]].append(features.past_match(players[idx], team_sums))
            elif players[idx]["season"] == build.CURRENT:
                missing_fotmob_fixtures.add(int(players[idx]["fixture"]))
            q_idx += 1

    for gw in sorted(played_cur_by_gw):
        gw_fixtures = played_cur_by_gw[gw]
        inferred_dl = min(f["kickoff"] for f in gw_fixtures) - features.DEADLINE
        real_dl = real_cur_deadlines.get(gw)
        gw_dl = min(inferred_dl, real_dl) if real_dl is not None else inferred_dl
        advance_to(gw_dl)
        league.start(build.CURRENT)
        pyramid.start(build.CURRENT)
        strength.fit(gw_dl)
        for f in gw_fixtures:
            mk, dc = e0_market.get((f["home"], f["away"]), (None, None))
            gh, ga = strength.goals(build.CURRENT, f["home"], f["away"])
            if dc is not None and next_features.conservative_odds_time(f["kickoff"]) <= gw_dl:
                cur_attack[(build.CURRENT, int(f["fixture"]), f["home"])] = dc["lh"]
                cur_attack[(build.CURRENT, int(f["fixture"]), f["away"])] = dc["la"]
            elif mk is not None and next_features.conservative_odds_time(f["kickoff"]) <= gw_dl:
                cur_attack[(build.CURRENT, int(f["fixture"]), f["home"])] = mk[3]
                cur_attack[(build.CURRENT, int(f["fixture"]), f["away"])] = mk[4]
            else:
                cur_attack[(build.CURRENT, int(f["fixture"]), f["home"])] = gh
                cur_attack[(build.CURRENT, int(f["fixture"]), f["away"])] = ga

    advance_to(dl_0)
    league.start(build.CURRENT)
    pyramid.start(build.CURRENT)
    strength.fit(dl_0)

    if missing_fotmob_fixtures:
        print(
            f"Warning: {len(missing_fotmob_fixtures)} finished {build.CURRENT} matches before deadline "
            f"have no FotMob page yet (3-day lag).",
            flush=True,
        )

    return {
        "league": league,
        "pyramid": pyramid,
        "strength": strength,
        "history": history,
        "prices": prices,
        "managers": managers,
        "cup_events": cup_events,
        "cur_attack": cur_attack,
        "real_cur_deadlines": real_cur_deadlines,
    }


def load_past_dataframe(dl_0, managers, cur_attack, real_cur_deadlines, finished_ids=None, players_started_at=None):
    """Build the past player-match DataFrame `p` needed by next_features builders.

    finished_ids: the FPL fixture ids that are finished at the snapshot. A current-season match that is not
    finished (not started, or in play) has no history yet: its rows would show a player as "did not play".
    players_started_at: when the download of the daily FPL player file began. A match that ended after that has
    placeholder or partial rows in the file, even when a newer snapshot says it is finished.
    """
    f, _ = next_features.fixture_table(build.SEASONS)
    fm_teams, fm_players = next_features.extract_fotmob(f)

    pcols = [
        *next_features.ROW_KEY, "gw", "code", "name", "position", "team", "opponent", "minutes",
        "starts", "fm_minutes", "fm_started", "fm_in_squad", "fm_xg", "fm_tackles", "fm_clearances",
        "fm_interceptions", "fm_blocks", "clean_sheets", "transfers_in", "transfers_out",
        "selected", "value",
    ]
    raw_stat_cols = sorted(
        set(pcols + list(next_features.STATS.values())).difference(
            {"cbit", "def_hit", "mid_hit", "open_xg", "set_xg", "header_xg", "pen_xg"}
        )
    )
    p = pd.read_csv(model.PLAYERS, usecols=raw_stat_cols, low_memory=False)
    p = p.loc[p["season"].isin(build.SEASONS)].copy()
    if finished_ids is not None:
        unfinished = p["season"].eq(build.CURRENT) & ~p["fixture"].astype(int).isin(finished_ids)
        p = p.loc[~unfinished].copy()
    p = p.merge(f[[*next_features.MATCH_KEY, "ready"]], on=next_features.MATCH_KEY, validate="many_to_one")
    if players_started_at is not None:
        too_early = p["season"].eq(build.CURRENT) & (p["ready"] > pd.Timestamp(players_started_at))
        p = p.loc[~too_early].copy()
    p[["team", "opponent"]] = p[["team", "opponent"]].replace(build.TEAM_NAMES)
    p = p.merge(
        fm_teams[[*next_features.TEAM_KEY, "coach", "backline", "tm_passes_for"]].rename(
            columns={"tm_passes_for": "team_passes"}
        ),
        on=next_features.TEAM_KEY,
        how="left",
        validate="many_to_one",
    )
    p = p.merge(fm_players, on=[*next_features.MATCH_KEY, "code"], how="left", validate="many_to_one")

    # For current-season matches still inside FotMob's 3-day lag, recover start/in-squad from FPL starts & minutes.
    missing_fm = p["season"].eq(build.CURRENT) & p["fm_started"].isna() & p["starts"].notna()
    if missing_fm.any():
        p.loc[missing_fm, "fm_started"] = p.loc[missing_fm, "starts"].eq(1)
        need_sq = missing_fm & p["fm_in_squad"].isna()
        p.loc[need_sq, "fm_in_squad"] = p.loc[need_sq, "minutes"].gt(0)

    p["cbit"] = p[["fm_tackles", "fm_clearances", "fm_interceptions", "fm_blocks"]].sum(axis=1, min_count=1)
    p["def_hit"] = p["cbit"].ge(10).where(p["cbit"].notna()).astype(float)
    p["mid_hit"] = (p["cbit"] + p["fm_recoveries"]).ge(12).where(p["cbit"].notna()).astype(float)
    p["pen_xg"] = (p["fm_xg"] - p["fm_npxg"]).clip(lower=0.0)
    p["coach"] = p["coach"].astype(float)

    p["m_price"] = p["value"].astype(float) / 10.0
    mgr_vals = [managers.get((s, str(int(g))), np.nan) for s, g in zip(p["season"], p["gw"])]
    p["m_ownership"] = p["selected"].astype(float) / np.asarray(mgr_vals, dtype=float)

    p["best_attack"] = np.nan
    p["fc_chance"] = np.nan
    if next_features.OUT_PKL.exists():
        hist_nf = pd.read_pickle(next_features.OUT_PKL)[[*next_features.ROW_KEY, "best_attack", "fc_chance"]]
        hist_nf = hist_nf.set_index(next_features.ROW_KEY)
        joined = p.set_index(next_features.ROW_KEY).index
        p["best_attack"] = hist_nf["best_attack"].reindex(joined).to_numpy()
        p["fc_chance"] = hist_nf["fc_chance"].reindex(joined).to_numpy()

    cur_mask = p["season"].eq(build.CURRENT)
    if cur_mask.any():
        cur_keys = list(zip(p.loc[cur_mask, "season"], p.loc[cur_mask, "fixture"].astype(int), p.loc[cur_mask, "team"]))
        p.loc[cur_mask, "best_attack"] = [cur_attack.get(k, np.nan) for k in cur_keys]

        cur_gws = sorted(int(g) for g in p.loc[cur_mask, "gw"].unique())
        gw_starts = f.loc[f["season"].eq(build.CURRENT) & f["gw"].isin(cur_gws)].groupby("gw")["kickoff"].min()
        gw_deadlines = {}
        for gw in cur_gws:
            kt = gw_starts.get(gw)
            inf_dl = (kt - features.DEADLINE).to_pydatetime() if pd.notna(kt) else None
            real_dl = real_cur_deadlines.get(gw)
            if inf_dl is not None and real_dl is not None:
                gw_deadlines[gw] = min(inf_dl, real_dl)
            elif real_dl is not None:
                gw_deadlines[gw] = real_dl
            elif inf_dl is not None:
                gw_deadlines[gw] = inf_dl

        chance_map = _load_current_season_history_news(gw_deadlines)
        cur_chances = [
            chance_map.get((int(g), int(code)), np.nan)
            for g, code in zip(p.loc[cur_mask, "gw"], p.loc[cur_mask, "code"])
        ]
        p.loc[cur_mask, "fc_chance"] = cur_chances
        cov = float(np.mean(np.isfinite(cur_chances))) if cur_chances else 0.0
        if cov == 0.0:
            print(f"Warning: 0% pre-deadline injury news coverage on played {build.CURRENT} rows.", flush=True)
        else:
            print(f"Past {build.CURRENT} pre-deadline injury news coverage: {cov:.1%}", flush=True)

    p = p.loc[p["ready"].notna() & (p["ready"] < pd.Timestamp(dl_0))].copy()
    if finished_ids is not None:
        absent = sorted(finished_ids - set(p.loc[p["season"].eq(build.CURRENT), "fixture"].astype(int)))
        if absent:
            print(
                f"Warning: {len(absent)} finished {build.CURRENT} matches have no usable player rows (fixtures {absent[:8]}). "
                "The FPL player files are saved once a day and the download of today's copy began before these matches "
                "ended, so they are missing in the history until the next daily download.",
                flush=True,
            )
    return p, f, fm_teams


def build_live_features(bootstrap, fpl_fixtures, target_events, snap_dt, state, past_df, f_table, fm_teams):
    """Build the full 250-column feature table for all upcoming fixtures in `target_events`.

    Returns the table, the number of matches in the first gameweek, and how many of them have betting odds.
    """
    first_gw = int(target_events[0]["id"])
    dl_0 = build.kickoff(target_events[0]["deadline_time"])
    dl_0_ts = pd.Timestamp(dl_0)
    snap_ts = pd.Timestamp(snap_dt)

    fpl_teams = {int(t["id"]): t for t in bootstrap["teams"]}
    fotmob_team_by_id = {tid: build.TEAM_NAMES[t["name"]] for tid, t in fpl_teams.items()}
    total_managers = float(bootstrap.get("total_players") or 0)
    if total_managers <= 0:
        total_managers = max(
            state["managers"].get((build.CURRENT, str(first_gw - 1)), 1.0),
            1.0,
        )

    events_by_team = defaultdict(list)
    gw_matches_by_team = defaultdict(list)
    target_gw_ids = {int(e["id"]) for e in target_events}
    upcoming_fixtures = []

    for fx in fpl_fixtures:
        if not fx.get("kickoff_time"):
            continue
        kt = build.kickoff(fx["kickoff_time"])
        home = fotmob_team_by_id[int(fx["team_h"])]
        away = fotmob_team_by_id[int(fx["team_a"])]
        events_by_team[home].append((kt, False))
        events_by_team[away].append((kt, False))
        ev = fx.get("event")
        if ev is not None and int(ev) in target_gw_ids and not fx.get("finished"):
            ev_int = int(ev)
            gw_matches_by_team[(ev_int, home)].append((kt, int(fx["id"])))
            gw_matches_by_team[(ev_int, away)].append((kt, int(fx["id"])))
            upcoming_fixtures.append((ev_int, int(fx["id"]), kt, home, away, int(fx["team_h"]), int(fx["team_a"])))

    for team, cups in state["cup_events"].items():
        events_by_team[team] += [(t, True) for t, known_at in cups if known_at <= dl_0]
    for team in events_by_team:
        events_by_team[team].sort()

    if not upcoming_fixtures:
        return pd.DataFrame(), 0, 0

    players_by_team = defaultdict(list)
    elements = [e for e in bootstrap["elements"] if int(e["element_type"]) != build.MANAGER]
    news_by_elem = {int(e["id"]): parse_element_news(e, snap_dt) for e in elements}
    for e in elements:
        players_by_team[int(e["team"])].append(e)

    upcoming_odds = load_upcoming_market_odds(dl_0)
    base_rows = []
    extra_direct_rows = []
    activity_rows = []
    expected_back_list = []
    confirmed_absent_list = []
    first_gw_fixtures_total = 0
    first_gw_fixtures_with_odds = 0

    for gw, fx_id, kt, home_fm, away_fm, home_id, away_id in sorted(upcoming_fixtures, key=lambda x: (x[0], x[2], x[1])):
        is_first_gw = gw == first_gw
        up_entry = upcoming_odds.get((home_fm, away_fm))
        if up_entry is not None and abs((kt.date() - up_entry[0]).days) <= 7:
            up_mk = up_entry[1] if features.odds_time(kt) <= dl_0 else None
            up_dc = up_entry[2] if next_features.conservative_odds_time(kt) <= dl_0 else None
        else:
            up_mk, up_dc = None, None
        if is_first_gw:
            first_gw_fixtures_total += 1
            if up_dc is not None or up_mk is not None:
                first_gw_fixtures_with_odds += 1

        kt_ts = pd.Timestamp(kt)
        for side_home, team_id, team_fm, opp_fm in (
            (True, home_id, home_fm, away_fm),
            (False, away_id, away_fm, home_fm),
        ):
            facts = features.schedule_facts(events_by_team[team_fm], kt)
            opp_facts = features.schedule_facts(events_by_team[opp_fm], kt)
            order = sorted(gw_matches_by_team[(gw, team_fm)])
            n_matches = len(order)
            m_dgw = 0 if n_matches == 1 else 1 + [fid for _, fid in order].index(fx_id)
            # Pass empty odds dict so upcoming fixtures NEVER read post-deadline E0/odds.csv rows.
            tf = features.team_features(
                state["league"], state["strength"], {},
                build.CURRENT, str(fx_id), team_fm, opp_fm, side_home, kt, dl_0,
            )
            if up_mk is not None:
                p_home, p_draw, p_away, g_home, g_away = up_mk
                tf.update({
                    "t_mkt_goals": g_home if side_home else g_away,
                    "o_mkt_goals": g_away if side_home else g_home,
                    "t_mkt_win": p_home if side_home else p_away,
                    "mkt_draw": p_draw,
                })
            tf["pyr_elo_diff"] = state["pyramid"].ratings[team_fm] - state["pyramid"].ratings[opp_fm]

            if up_dc is not None:
                mkt_dc_attack = up_dc["lh"] if side_home else up_dc["la"]
                mkt_dc_against = up_dc["la"] if side_home else up_dc["lh"]
                mkt_dc_cs = up_dc["home_cs"] if side_home else up_dc["away_cs"]
                mkt_dc_conc_pairs = up_dc["home_conc_pairs"] if side_home else up_dc["away_conc_pairs"]
                ah_val = up_dc["ah_line"]
                mkt_ah_team = (-ah_val if side_home else ah_val) if ah_val is not None else np.nan
                mkt_has_odds = 1.0
            else:
                mkt_dc_attack = mkt_dc_against = mkt_dc_cs = mkt_dc_conc_pairs = mkt_ah_team = np.nan
                mkt_has_odds = 0.0

            best_attack = (
                mkt_dc_attack if np.isfinite(mkt_dc_attack)
                else (tf["t_mkt_goals"] if tf["t_mkt_goals"] is not None else tf["t_ts_goals"])
            )
            best_against = (
                mkt_dc_against if np.isfinite(mkt_dc_against)
                else (tf["o_mkt_goals"] if tf["o_mkt_goals"] is not None else tf["o_ts_goals"])
            )
            best_attack = max(float(best_attack if best_attack is not None else 1.45), 0.25)
            best_against = max(float(best_against if best_against is not None else 1.45), 0.25)

            for e in players_by_team[team_id]:
                elem_id = int(e["id"])
                code = int(e["code"])
                code_str = str(code)
                pos = POSITIONS[int(e["element_type"])]
                price_now = float(e["now_cost"]) / 10.0
                own_frac = float(e.get("selected_by_percent") or 0.0) / 100.0
                tr_in = float(e.get("transfers_in_event") or 0.0)
                tr_out = float(e.get("transfers_out_event") or 0.0)

                p_hist = state["prices"].get((build.CURRENT, code_str), {})
                old_gws = [g for g in p_hist if g <= first_gw - features.PRICE_GWS]
                price_chg = price_now - p_hist[max(old_gws)] if old_gws else np.nan

                pf = features.player_features(state["history"][code_str], {"team": team_fm, "position": pos})

                raw_status = e.get("status")
                raw_chance = e.get("chance_of_playing_next_round")
                if raw_chance is not None:
                    fc_chance = float(raw_chance)
                elif raw_status == "a":
                    fc_chance = 100.0
                elif raw_status in ("u", "n"):
                    fc_chance = 0.0
                else:
                    fc_chance = np.nan
                fc_status = raw_status if raw_status in next_features.STATUS else np.nan
                news_added = e.get("news_added")
                fc_news_age_h = (
                    (dl_0 - build.kickoff(news_added)).total_seconds() / 3600.0
                    if news_added else np.nan
                )
                ni = news_by_elem[elem_id]
                has_text = ni["fc_news_has_text"]
                loan_out = ni["fc_news_loan_out"]
                suspended = ni["fc_news_suspended"]
                illness_knock = ni["fc_news_illness_knock"]
                muscle_joint = ni["fc_news_muscle_joint"]
                exp_back = ni["fc_expected_back_dt"]
                ret_dt = ni["return_dt"]
                has_future_ret = pd.notna(ret_dt) and ret_dt > snap_ts
                fc_ep_next = (_opt_float(e.get("ep_next")) / n_matches) if is_first_gw else np.nan

                # Per-fixture availability and return-date rules:
                # 1. Never override FPL 0% in GW0 match 1; a past return date means the absence continues.
                # 2. A dated injury/suspension whose future return date is after kickoff rules the player out.
                # 3. For DGW match 2 and future GWs, only clear an injury/suspension when a future return date passes.
                is_after_first_fixture = (not is_first_gw) or (m_dgw >= 2)
                confirmed_absent = False
                if fc_status in ("u", "n"):
                    fc_chance = 0.0
                    confirmed_absent = True
                elif not is_after_first_fixture:
                    if fc_chance == 0.0 or (fc_status in ("i", "s") and has_future_ret and kt_ts < ret_dt):
                        fc_chance = 0.0
                        confirmed_absent = True
                else:
                    if fc_status in ("i", "s"):
                        if has_future_ret and kt_ts >= ret_dt:
                            fc_chance = 100.0
                            fc_status = "a"
                            has_text = loan_out = suspended = illness_knock = muscle_joint = 0.0
                            exp_back = pd.NaT
                            fc_news_age_h = np.nan
                        else:
                            fc_chance = 0.0
                            confirmed_absent = True
                    elif fc_status == "d":
                        if not is_first_gw and (not has_future_ret or kt_ts >= ret_dt):
                            fc_chance = 100.0
                            fc_status = "a"
                            has_text = loan_out = suspended = illness_knock = muscle_joint = 0.0
                            exp_back = pd.NaT
                            fc_news_age_h = np.nan

                base_row = {
                    "season": build.CURRENT,
                    "gw": gw,
                    "fixture": fx_id,
                    "element": elem_id,
                    "code": code,
                    "name": f"{e['first_name']} {e['second_name']}",
                    "team": team_fm,
                    "opponent": opp_fm,
                    "kickoff_time": kt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "kickoff": kt_ts,
                    "deadline": dl_0_ts,
                    "news_chance": fc_chance,
                    **tf,
                    **pf,
                    "m_home": int(side_home),
                    "position": pos,
                    "m_price": price_now,
                    "m_rest_days": facts["rest"],
                    "m_games_14d": facts["busy"],
                    "m_cup_before": facts["cup_before"],
                    "m_cup_after": facts["cup_after"],
                    "m_dgw": m_dgw,
                    "m_net_transfers": (tr_in - tr_out) / total_managers,
                    "m_ownership": own_frac,
                    "m_price_change": price_chg,
                    "m_days_to_next": facts["next"],
                    "o_rest_days": opp_facts["rest"],
                }
                base_rows.append(base_row)

                direct = {
                    "fc_chance": fc_chance,
                    "fc_status": fc_status,
                    "fc_news_age_h": fc_news_age_h,
                    "fc_ep_next": fc_ep_next,
                    "fc_news_has_text": has_text,
                    "fc_news_loan_out": loan_out,
                    "fc_news_suspended": suspended,
                    "fc_news_illness_knock": illness_knock,
                    "fc_news_muscle_joint": muscle_joint,
                    "fc_cost_change_start": _opt_float(e.get("cost_change_start"), 0.1),
                    "fc_cost_change_event": _opt_float(e.get("cost_change_event"), 0.1),
                    "fc_form": _opt_float(e.get("form"), 1.0),
                    "mkt_dc_attack": mkt_dc_attack,
                    "mkt_dc_against": mkt_dc_against,
                    "mkt_dc_cs": mkt_dc_cs,
                    "mkt_dc_conc_pairs": mkt_dc_conc_pairs,
                    "mkt_ah_team": mkt_ah_team,
                    "mkt_has_odds": mkt_has_odds,
                    "best_attack": best_attack,
                    "best_against": best_against,
                }
                for out_name, src_key in ORDERS.items():
                    direct[out_name] = np.nan if src_key not in e else float(e[src_key] or 0)
                extra_direct_rows.append(direct)
                expected_back_list.append(exp_back)
                confirmed_absent_list.append(confirmed_absent)

                sel_est = max(10000.0, own_frac * total_managers)
                activity_rows.append((tr_in / sel_est, tr_out / sel_est, (tr_in - tr_out) / sel_est))

    print(
        f"Opening odds coverage for GW{first_gw}: {first_gw_fixtures_with_odds} of {first_gw_fixtures_total} fixtures",
        flush=True,
    )

    data = pd.DataFrame(base_rows)
    for col in features.PLAYER + features.TEAM + features.MATCH_FACTS:
        if col != "position":
            data[col] = pd.to_numeric(data[col], errors="coerce")
    data["position"] = data["position"].astype("category")

    direct_df = pd.DataFrame(extra_direct_rows)
    direct_df["fc_status"] = pd.Categorical(direct_df["fc_status"], categories=next_features.STATUS)
    exp_back_s = pd.to_datetime(pd.Series(expected_back_list), utc=True)
    direct_df["fc_days_to_back"] = (
        (exp_back_s - data["kickoff"]).dt.total_seconds().div(86400.0).clip(lower=-30.0, upper=180.0)
    )

    q = data[[
        *next_features.ROW_KEY, "gw", "team", "code", "position", "opponent",
        "m_price", "m_ownership", "deadline",
    ]].copy()
    q["best_attack"] = direct_df["best_attack"]
    q["best_against"] = direct_df["best_against"]

    teams_hist = fm_teams.merge(f_table[[*next_features.MATCH_KEY, "ready"]], on=next_features.MATCH_KEY)
    teams_hist = teams_hist.loc[teams_hist["ready"].notna() & (teams_hist["ready"] < dl_0_ts)]
    teams_hist = teams_hist.loc[teams_hist["coach"].notna()].sort_values("ready", kind="stable").copy()
    teams_hist["team_coach_n"] = teams_hist.groupby(["team", "coach"]).cumcount() + 1
    teams_hist["matches_with_backline"] = teams_hist.groupby(["team", "backline"]).cumcount()
    coach_lk = next_features.lookup(
        q, teams_hist, ["team"], ["coach", "backline", "team_coach_n", "matches_with_backline"]
    ).drop(columns="ready")
    q["coach"] = coach_lk["coach"].astype(float)
    for col in ("backline", "team_coach_n", "matches_with_backline"):
        direct_df[col] = coach_lk[col]

    act_df = pd.DataFrame(activity_rows, columns=["in_relative", "out_relative", "net_relative"])

    parts = [
        direct_df,
        next_features.minutes_history(q, past_df),
        next_features.talent_history(q, past_df),
        next_features.pass_history(q, past_df),
        next_features.matchup_history(q, past_df, fm_teams, f_table),
        act_df,
    ]
    extra = pd.concat(parts, axis=1)
    in_snapshot = pd.Series(1.0, index=data.index)
    fc_team = data["team"]
    ctx = next_features.context_inputs(data, extra, in_snapshot, fc_team)
    extra = extra.join(ctx)

    confirmed_absent = np.asarray(confirmed_absent_list, dtype=bool)
    extra["_confirmed_absent"] = confirmed_absent
    dgw2_absent = confirmed_absent & data["m_dgw"].gt(1).to_numpy()
    if dgw2_absent.any():
        extra.loc[dgw2_absent, "fc_in_pool"] = 0.0

    overlap = [c for c in extra.columns if c in data.columns]
    if overlap:
        extra = extra.drop(columns=overlap)
    return pd.concat([data, extra], axis=1).copy(), first_gw_fixtures_total, first_gw_fixtures_with_odds


def summarize_players(bootstrap, fpl_fixtures, target_events, fixture_rows, run_id=""):
    """Aggregate fixture predictions to one row per player across the horizon."""
    target_gws = [int(e["id"]) for e in target_events]
    fpl_teams = {int(t["id"]): t for t in bootstrap["teams"]}

    opp_labels = defaultdict(list)
    for fx in sorted(fpl_fixtures, key=lambda x: (x.get("kickoff_time") or "", int(x["id"]))):
        ev = fx.get("event")
        if ev is None or int(ev) not in target_gws or fx.get("finished") or not fx.get("kickoff_time"):
            continue
        ev_int = int(ev)
        th, ta = int(fx["team_h"]), int(fx["team_a"])
        opp_labels[(ev_int, th)].append(f"{fpl_teams[ta]['short_name']} (H)")
        opp_labels[(ev_int, ta)].append(f"{fpl_teams[th]['short_name']} (A)")

    if not fixture_rows.empty:
        pred_by_elem_gw = fixture_rows.groupby(["element", "gw"])["pred"].sum().to_dict()
    else:
        pred_by_elem_gw = {}
    # The chance to start the first match of the next gameweek (a double gameweek has two matches).
    start_by_elem = {}
    if target_gws and not fixture_rows.empty and "p_start" in fixture_rows.columns:
        first = fixture_rows.loc[fixture_rows["gw"].eq(target_gws[0])].sort_values(["kickoff", "fixture"])
        first = first.drop_duplicates("element")
        start_by_elem = dict(zip(first["element"].astype(int), first["p_start"]))

    rows = []
    for e in bootstrap["elements"]:
        if int(e["element_type"]) == build.MANAGER:
            continue
        elem_id = int(e["id"])
        team_id = int(e["team"])
        team_info = fpl_teams[team_id]
        raw_status = e.get("status") or ""
        raw_chance = e.get("chance_of_playing_next_round")
        if raw_chance is not None:
            chance_val = int(round(float(raw_chance)))
        elif raw_status == "a":
            chance_val = 100
        elif raw_status in ("u", "n"):
            chance_val = 0
        else:
            chance_val = ""
        buyable = bool(e.get("can_select", True)) and not bool(e.get("removed", False)) and raw_status != "u"

        row = {
            "code": int(e["code"]),
            "element": elem_id,
            "name": e["web_name"],
            "full_name": f"{e['first_name']} {e['second_name']}",
            "club": team_info["name"],
            "club_short": team_info["short_name"],
            "position": POSITIONS[int(e["element_type"])],
            "price": round(float(e["now_cost"]) / 10.0, 1),
            "status": raw_status,
            "chance": chance_val,
            "news": (e.get("news") or "").strip(),
            "start_0": int(round(100 * float(start_by_elem[elem_id]))) if elem_id in start_by_elem else "",
            "buyable": buyable,
            "next_gw": target_gws[0] if target_gws else "",
            "run_id": run_id,
        }
        preds = []
        for idx, gw in enumerate(target_gws):
            val = float(pred_by_elem_gw.get((elem_id, gw), 0.0))
            preds.append(val)
            row[f"pred_{idx}"] = round(val, 2)
            opps = opp_labels.get((gw, team_id), [])
            row[f"opp_{idx}"] = ", ".join(opps) if opps else "BLANK"
        row["pred_3gw"] = round(sum(preds[:3]), 2)
        row["pred_5gw"] = round(sum(preds[:5]), 2)
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df["code"].is_unique:
        dups = sorted(df.loc[df["code"].duplicated(), "code"].unique().tolist())
        raise ValueError(f"Duplicate FPL player codes in bootstrap-static: {dups}")
    if not df["element"].is_unique:
        dups = sorted(df.loc[df["element"].duplicated(), "element"].unique().tolist())
        raise ValueError(f"Duplicate FPL element IDs in bootstrap-static: {dups}")
    if "pred_0" in df.columns:
        df = df.sort_values(["pred_0", "pred_3gw", "code"], ascending=[False, False, True]).reset_index(drop=True)
    return df


def pick_best_squad(players_df):
    """Solve the exact globally optimal 15-player squad for the next gameweek on the full pool."""
    pool = players_df[["code", "club", "position", "price", "buyable", "pred_0"]].copy()
    pool["sell"] = pool["price"]
    pool["owned"] = False
    team = optimize.solve(pool.reset_index(drop=True), [1.0], bank=BUDGET, free_transfers=None, chip=None)
    if team is None:
        raise ValueError("the solver found no legal squad")
    return team


def write_outputs(players_df, team, target_events, data_date, snap_dt, bundle, status, run_id, odds=None, out_dir=None):
    """Prepare both temporary files completely, then swap them into out_dir (default docs/) with rollback on error."""
    out = Path(out_dir) if out_dir else DOCS
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "predictions.csv"
    json_path = out / "team.json"
    updated_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    gws = [int(e["id"]) for e in target_events]
    first_event = target_events[0] if target_events else None

    by_code = players_df.set_index("code").to_dict(orient="index")
    pos_rank = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}

    def player_card(code):
        p = by_code[int(code)]
        ch = p["chance"]
        return {
            "code": int(code),
            "element": int(p["element"]),
            "name": p["name"],
            "full_name": p["full_name"],
            "club": p["club"],
            "club_short": p["club_short"],
            "position": p["position"],
            "price": float(p["price"]),
            "pred_0": float(p["pred_0"]),
            "pred_3gw": float(p["pred_3gw"]),
            "pred_5gw": float(p["pred_5gw"]),
            "opp_0": p["opp_0"],
            "chance": int(ch) if ch != "" and pd.notna(ch) else None,
            "status": p["status"],
            "news": p["news"],
            "is_captain": int(code) == int(team["captain"]),
            "is_vice": int(code) == int(team["vice"]),
        }

    if team is not None:
        starters = sorted(
            [player_card(c) for c in team["starters"]],
            key=lambda x: (pos_rank[x["position"]], -x["pred_0"], x["code"]),
        )
        bench = [player_card(c) for c in team["bench"]]
        squad_cost = round(sum(p["price"] for p in starters + bench), 1)
        starters_pts = round(sum(p["pred_0"] for p in starters), 2)
        cap_pts = round(by_code[int(team["captain"])]["pred_0"], 2)
        bench_pts = round(sum(p["pred_0"] for p in bench), 2)
        expected_points = round(starters_pts + cap_pts, 2)
        objective = round(float(team["predicted"]), 2)
        captain = int(team["captain"])
        vice = int(team["vice"])
    else:
        starters, bench = [], []
        squad_cost = starters_pts = cap_pts = bench_pts = expected_points = objective = 0.0
        captain = vice = None

    payload = {
        "run_id": run_id,
        "status": status,
        "season": build.CURRENT,
        "next_gw": gws[0] if gws else None,
        "gws": gws,
        "deadline": first_event["deadline_time"] if first_event else None,
        "updated": updated_iso,
        "data_date": data_date,
        "snapshot_time": snap_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_version": bundle["version"],
        "odds": odds,  # {"fixtures": matches in the first gameweek, "with_odds": how many have betting odds}
        "budget": BUDGET,
        "cost": squad_cost,
        "expected_points": expected_points,
        "starters_points": starters_pts,
        "captain_bonus": cap_pts,
        "bench_points": bench_pts,
        "objective": objective,
        "captain": captain,
        "vice": vice,
        "starters": starters,
        "bench": bench,
    }

    tmp_csv = csv_path.with_suffix(".csv.tmp")
    tmp_json = json_path.with_suffix(".json.tmp")
    bak_csv = csv_path.with_suffix(".csv.bak")
    bak_json = json_path.with_suffix(".json.bak")
    had_prev = {csv_path: csv_path.exists(), json_path: json_path.exists()}
    backed_up = []  # the files with a complete backup. Both backups are made before the first rename.
    try:
        players_df.to_csv(tmp_csv, index=False, quoting=csv.QUOTE_MINIMAL)
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        for path, bak in ((csv_path, bak_csv), (json_path, bak_json)):
            if had_prev[path]:
                shutil.copy2(path, bak)
                backed_up.append(path)
        os.replace(tmp_csv, csv_path)
        os.replace(tmp_json, json_path)
    except BaseException:  # also Ctrl+C. Whatever step it came at, the CSV and the JSON must belong to one run.
        for path, bak in ((csv_path, bak_csv), (json_path, bak_json)):
            if path in backed_up:
                os.replace(bak, path)  # only a complete backup goes back. Before the first rename the file is intact.
            elif not had_prev[path] and path.exists():
                path.unlink()
        for path in (tmp_csv, tmp_json, bak_csv, bak_json):  # also a half-written backup
            if path.exists():
                try:
                    path.unlink()
                except OSError:
                    pass
        raise
    for bak in (bak_csv, bak_json):
        if bak.exists():
            try:
                bak.unlink()
            except OSError:
                pass
    return payload


def history_path(season, gw):
    return HISTORY_DIR / f"{season}-gw{int(gw):02d}.json"


def archive_team(payload):
    """Keep a copy of the published team for the track record.

    Only a live run that writes into docs/ calls this. It replaces the copy of its gameweek:
    the last run before the deadline is the one that people saw.
    """
    path = history_path(payload["season"], payload["next_gw"])
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({**payload, "mode": "live"}, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def team_real_points(team, played_by, points):
    """The real FPL points of a saved team: automatic substitutions, then the captain counts twice.

    played_by: {element: True if FPL counts the player as played}. points: {element: points}, both for
    the gameweek. A player who only got a card on the bench counts as played. The bench order is the substitution order,
    the bench goalkeeper replaces only the goalkeeper, and a substitution must keep a legal formation
    (1 GK, at least 3 DEF, 2 MID and 1 FWD). If the captain did not play, the vice-captain counts twice.
    The FPL flag `played` decides both. (The evaluation of past seasons has only minutes: a close approximation.)
    """
    played = lambda p: bool(played_by.get(p["element"], False))
    xi = list(team["starters"])
    bench = list(team["bench"])
    for i, starter in enumerate(xi):
        if played(starter):
            continue
        for sub in bench:
            if not played(sub) or (sub["position"] == "GK") != (starter["position"] == "GK"):
                continue
            trial = xi[:i] + [sub] + xi[i + 1:]
            count = lambda pos: sum(p["position"] == pos for p in trial)
            if count("DEF") >= 3 and count("MID") >= 2 and count("FWD") >= 1:
                xi[i] = sub
                bench.remove(sub)
                break
    total = sum(points.get(p["element"], 0) for p in xi)
    on_pitch = {p["element"] for p in xi}
    cards = {p["code"]: p for p in team["starters"]}
    for code in (team["captain"], team["vice"]):
        p = cards.get(code)
        if p and p["element"] in on_pitch and played(p):
            return total + points.get(p["element"], 0), p["name"], points.get(p["element"], 0)
    return total, None, 0


def update_track_record(allow_fetch):
    """Score each saved team whose gameweek is finished and write docs/track.json.

    The real points come from the FPL API (event/{gw}/live). Each file is saved once in
    data/raw/fpl_api/{season}/event_live/. The FPL average and top score come from bootstrap-static.
    """
    season = build.CURRENT
    saved = sorted(HISTORY_DIR.glob(f"{season}-gw*.json")) if HISTORY_DIR.is_dir() else []
    if not saved:
        return
    teams = []
    for path in saved:
        with open(path, encoding="utf-8") as f:
            teams.append(json.load(f))

    events = {e["id"]: e for e in load_live_snapshot()[0]["events"]}
    done = lambda gw: events.get(gw, {}).get("finished") and events.get(gw, {}).get("data_checked")
    if allow_fetch and not all(done(t["next_gw"]) for t in teams):
        past_deadline = [t for t in teams if build.kickoff(t["deadline"]) < datetime.now(timezone.utc)]
        if any(not done(t["next_gw"]) for t in past_deadline):
            try:
                fetch_fresh_fpl_snapshot()
                events = {e["id"]: e for e in load_live_snapshot()[0]["events"]}
            except Exception as exc:
                print(f"Warning: FPL snapshot for the track record failed ({exc}).", flush=True)

    rows = []
    for team in teams:
        gw = team["next_gw"]
        if team.get("status") != "ok" or not done(gw):
            continue
        live_path = Path(build.RAW) / "fpl_api" / season / "event_live" / f"gw{gw:02d}.json"
        if not live_path.exists():
            if not allow_fetch:
                continue
            try:
                data = fetch.get(fetch.FPL_URL.format(path=f"event/{gw}/live/"))
                json.loads(data)
                fetch.save(str(live_path), data)
            except Exception as exc:
                print(f"Warning: real points of GW{gw} failed ({exc}).", flush=True)
                continue
            finally:
                fetch.wait()
        with open(live_path, encoding="utf-8") as f:
            stats = {e["id"]: e["stats"] for e in json.load(f)["elements"]}
        # FPL says in "played" who counts as played. Older files have only the minutes.
        played_by = {k: bool(v.get("played", v["minutes"] > 0)) for k, v in stats.items()}
        points = {k: v["total_points"] for k, v in stats.items()}
        real, captain, captain_points = team_real_points(team, played_by, points)
        rows.append({
            "gw": gw,
            "mode": team.get("mode", "live"),
            "predicted": team["expected_points"],
            "real": real,
            "average": events[gw].get("average_entry_score"),
            "highest": events[gw].get("highest_score"),
            "captain": captain,
            "captain_points": captain_points,
        })

    tmp = TRACK_JSON.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"season": season, "gameweeks": rows}, f, indent=2, ensure_ascii=False)
    os.replace(tmp, TRACK_JSON)
    print(f"Saved {TRACK_JSON.relative_to(ROOT)} ({len(rows)} finished gameweeks).", flush=True)


def shown(path):
    """A path for the log: relative to the project when it is inside it."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def check_setup(no_build):
    """Stop at once, with the fix, when a file is missing that a fresh clone does not have.

    The data and the model are not in git (see .gitignore). Without this check, a first run
    would download data for some minutes and then fail with a long error.
    It looks at a fresh clone. It does not look for a damaged data folder.
    """
    clone = "git clone https://github.com/zaki2993/footP data/raw/footP"
    # Name the Python that runs now: the fix then works without an activated venv.
    exe = Path(sys.executable) if sys.executable else None
    python = shlex.quote(str(exe.relative_to(ROOT) if exe.is_relative_to(ROOT) else exe)) if exe else "python"
    needs = [(Path(build.RAW) / "fotmob" / "matches", f"{python} src/fetch.py")]
    footp = [build.OLD_ODDS, features.SECOND]  # the live features read both, also with --no-build
    if not no_build:
        footp.append(build.OLD_CUPS)  # only the build step reads this one
    needs += [(Path(path), clone) for path in footp]
    if no_build:  # --no-build reads the tables that the build step makes
        needs += [(Path(build.OUT) / name, f"{python} src/build.py")
                  for name in ("players.csv", "match_ids.csv", "cups.csv")]
    needs.append((next_model.MODEL_DIR / "manifest.json", f"{python} src/next_model.py --train"))
    fixes = {}  # the fix -> the first file that is missing for it
    for path, fix in needs:
        if not path.exists():
            fixes.setdefault(fix, path)
    if fixes:
        lines = [f"  {shown(path)} is missing. Run: {fix}" for fix, path in fixes.items()]
        raise SystemExit(
            "This run needs files that are not in git:\n" + "\n".join(lines)
            + '\nAGENTS.md describes the steps.'
        )


def main():
    parser = argparse.ArgumentParser(description="Build live FPL predictions and best squad.")
    parser.add_argument("--no-fetch", action="store_true", help="skip downloading raw data")
    parser.add_argument("--no-build", action="store_true", help="skip downloading and rebuilding processed tables")
    parser.add_argument("--snapshot", help="explicit saved FPL snapshot date folder (YYYY-MM-DD)")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON, help="upcoming gameweeks to predict (default 5)")
    parser.add_argument("--out-dir", help="write predictions.csv and team.json here (default: docs/ for a live run, "
                                          "data/processed/live_replay/ for a replay)")
    args = parser.parse_args()
    if args.horizon < 1 or args.horizon > 10:
        parser.error("--horizon must be between 1 and 10")
    if args.snapshot or args.no_build:
        args.no_fetch = True  # a replay and a run without the build use only the saved files
    out_dir = Path(args.out_dir) if args.out_dir else (REPLAY_DIR if args.snapshot else DOCS)
    publish = not args.snapshot and out_dir.resolve() == DOCS.resolve()  # only this changes the public record
    if not publish and (out_dir.resolve() == DOCS.resolve() or DOCS.resolve() in out_dir.resolve().parents):
        parser.error("a replay or a dry run must not write inside docs/ (the public site). Use another --out-dir.")
    check_setup(args.no_build)

    if not args.no_fetch and not args.no_build:
        refresh_current_season()
    bootstrap, fpl_fixtures, data_date, snap_dt = load_live_snapshot(snapshot=args.snapshot)
    check_live_snapshot(snap_dt, replay=bool(args.snapshot))
    if not args.no_build:
        rebuild_processed()

    print("Step 3/4: build live features and predict points", flush=True)
    bundle = next_model.load_saved()
    run_id = uuid.uuid4().hex[:12]
    first_gw, target_events = select_target_gameweeks(bootstrap["events"], args.horizon, snap_dt)

    if not target_events:
        print("No upcoming deadline after the snapshot: the season is over, or its last deadline has passed.", flush=True)
        players_df = summarize_players(bootstrap, fpl_fixtures, [], pd.DataFrame(), run_id=run_id)
        write_outputs(players_df, None, [], data_date, snap_dt, bundle, status="season_complete", run_id=run_id,
                      out_dir=out_dir)
        print(f"Saved predictions.csv and team.json in {shown(out_dir)} (season_complete).", flush=True)
        if publish:
            update_track_record(allow_fetch=not args.no_fetch)  # the last gameweek is scored after the last deadline
        return

    dl_0 = build.kickoff(target_events[0]["deadline_time"])
    now = datetime.now(timezone.utc)
    gap_h = (dl_0 - snap_dt).total_seconds() / 3600.0
    print(
        f"Snapshot {data_date} ({snap_dt:%Y-%m-%d %H:%MZ}, {gap_h:.1f}h before deadline): "
        f"next GW{first_gw} (deadline {target_events[0]['deadline_time']}), "
        f"horizon {[int(e['id']) for e in target_events]}",
        flush=True,
    )
    if dl_0 < now:
        if not args.snapshot:
            raise SystemExit(
                f"GW{first_gw} deadline ({target_events[0]['deadline_time']}) has passed. "
                f"Refresh live data, or pass --snapshot {data_date} for an explicit replay."
            )
        print(
            f"Warning: GW{first_gw} deadline ({target_events[0]['deadline_time']}) is in the past (replay mode).",
            flush=True,
        )
    if gap_h > fplcache_features.MAX_AGE.total_seconds() / 3600.0:
        print(
            f"Warning: snapshot is {gap_h:.1f}h before deadline (older than the 72h training window).",
            flush=True,
        )

    finished_ids = {int(x["id"]) for x in fpl_fixtures if x.get("finished") or x.get("finished_provisional")}
    players_started_at = players_download_start(build.fpl_folder())
    state = load_historical_state(dl_0, bootstrap["events"], finished_ids, players_started_at)
    past_df, f_table, fm_teams = load_past_dataframe(
        dl_0, state["managers"], state["cur_attack"], state["real_cur_deadlines"], finished_ids, players_started_at
    )
    feat_df, first_gw_fixtures, first_gw_odds = build_live_features(
        bootstrap, fpl_fixtures, target_events, snap_dt, state, past_df, f_table, fm_teams
    )

    if not feat_df.empty:
        missing_cols = [c for c in bundle["columns"] if c not in feat_df.columns]
        if missing_cols:
            raise ValueError(f"Live feature table is missing model columns: {missing_cols}")
        pred = np.clip(next_model.predict_points(feat_df, bundle=bundle), 0.0, None)
        pred[feat_df["_confirmed_absent"].to_numpy(dtype=bool)] = 0.0
        feat_df["pred"] = pred
        if "lineup" in bundle["models"]:  # a model saved with --subset can have no line-up expert
            p_start = next_model.predict_start(feat_df, bundle=bundle)
            p_start[feat_df["_confirmed_absent"].to_numpy(dtype=bool)] = 0.0
            feat_df["p_start"] = p_start

    players_df = summarize_players(bootstrap, fpl_fixtures, target_events, feat_df, run_id=run_id)

    print(f"Step 4/4: optimize squad and write {shown(out_dir)}/", flush=True)
    if first_gw_fixtures == 0:
        team = None
        status = "blank_gameweek"
    else:
        team = pick_best_squad(players_df)
        status = "ok"

    if not args.snapshot and dl_0 <= datetime.now(timezone.utc):
        raise SystemExit(
            f"GW{first_gw} deadline ({target_events[0]['deadline_time']}) passed during run. Skip publish."
        )
    payload = write_outputs(
        players_df, team, target_events, data_date, snap_dt, bundle, status=status, run_id=run_id,
        odds={"fixtures": first_gw_fixtures, "with_odds": first_gw_odds}, out_dir=out_dir,
    )
    if publish:
        if status == "ok":
            archive_team(payload)
        update_track_record(allow_fetch=not args.no_fetch)

    if status == "ok":
        print(
            f"Saved predictions.csv ({len(players_df)} players) and team.json in {shown(out_dir)} "
            f"(GW{payload['next_gw']} XI+C {payload['expected_points']:.2f} pts, cost {payload['cost']:.1f}).",
            flush=True,
        )
        print("\nTop 10 players for next gameweek:")
        print(
            players_df[["name", "club_short", "position", "price", "opp_0", "pred_0", "pred_3gw", "chance"]]
            .head(10)
            .to_string(index=False)
        )
    else:
        print(
            f"Saved predictions.csv ({len(players_df)} players) and team.json in {shown(out_dir)} "
            f"({status} for GW{payload['next_gw']}).",
            flush=True,
        )


if __name__ == "__main__":
    main()
