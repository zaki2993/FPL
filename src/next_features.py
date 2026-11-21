"""Make causal pre-deadline features from FotMob, fplcache, and opening odds.

Usage:
  .venv/bin/python src/next_features.py
  .venv/bin/python src/next_features.py --final   2020-21 to 2026-27 -> FINAL_PKL (src/final_test.py only)

Builds data/processed/next_features.pkl aligned 1-to-1 with features.csv rows
(2020-21 to 2025-26 only; 2026-27 is locked and never read here).
--final (the final test only) also reads 2026-27 and writes data/processed/next_features_final.pkl.
It needs data/processed/fplcache_features_final.csv (fplcache_features.py --final). The 2020-21 to
2025-26 rows must be the same as in next_features.pkl, else the script stops.
Every feature uses only data available strictly before the gameweek deadline.
"""
import argparse
import csv
import glob
import gzip
import json
import lzma
import math
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import build
import features
import fetch
import fplcache_features
import model
from fplcache_features import FILE as FC_FILE
from fplcache_features import KEY as NEWS_KEY
from fplcache_features import MAX_AGE as FC_MAX_AGE
from fplcache_features import OUTPUT as NEWS_FILE
from fplcache_features import STATUS

ROOT = Path(model.ROOT)
OUT_PKL = ROOT / "data" / "processed" / "next_features.pkl"
TM_DIR = ROOT / "data" / "raw" / "transfermarkt"
SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
FINAL_PKL = ROOT / "data" / "processed" / "next_features_final.pkl"  # --final only
FINAL_SEASON = "2026-27"
# The football-data E0.csv columns of FINAL_SEASON -> the footP leagues_raw.csv columns (the same source).
E0_ODDS = {
    "avg_open_home_odds": "AvgH", "avg_open_draw_odds": "AvgD", "avg_open_away_odds": "AvgA",
    "avg_open_over25_odds": "Avg>2.5", "avg_open_under25_odds": "Avg<2.5",
    "b365_open_home_odds": "B365H", "b365_open_draw_odds": "B365D", "b365_open_away_odds": "B365A",
    "b365_open_over25_odds": "B365>2.5", "b365_open_under25_odds": "B365<2.5",
    "ah_open_line": "AHh", "avg_open_ah_home_odds": "AvgAHH", "avg_open_ah_away_odds": "AvgAHA",
    "b365_open_ah_home_odds": "B365AHH", "b365_open_ah_away_odds": "B365AHA",
}


def use_final():
    """Include 2026-27, read fplcache_features_final.csv and write FINAL_PKL (the final test only).

    next_features.pkl and the normal runs do not change.
    """
    global SEASONS, OUT_PKL, NEWS_FILE
    SEASONS = [*SEASONS, FINAL_SEASON] if FINAL_SEASON not in SEASONS else SEASONS
    OUT_PKL, NEWS_FILE = FINAL_PKL, fplcache_features.FINAL_OUTPUT

MATCH_KEY = ["season", "fixture"]
ROW_KEY = [*MATCH_KEY, "element"]
TEAM_KEY = [*MATCH_KEY, "team"]

SNAPSHOT = [
    "fc_chance", "fc_status", "fc_news_age_h",
    "fc_pen_order", "fc_fk_order", "fc_corner_order", "fc_ep_next",
]

STATS = {
    "g": "goals_scored",
    "a": "assists",
    "b": "bonus",
    "bps": "bps",
    "threat": "threat",
    "creation": "creativity",
    "ict": "ict_index",
    "xg": "fm_npxg",
    "xa": "fm_xa",
    "xgot": "fm_xgot",
    "shots": "fm_shots",
    "sot": "fm_shots_on_target",
    "touches": "fm_touches_opp_box",
    "chances": "fm_chances_created",
    "big_created": "fm_big_chances_created",
    "cbit": "cbit",
    "recoveries": "fm_recoveries",
    "goals_allowed": "goals_conceded",
    "yellow": "yellow_cards",
    "saves": "saves",
    "def_hit": "def_hit",
    "mid_hit": "mid_hit",
    "pen_xg": "pen_xg",
    "open_xg": "open_xg",
    "set_xg": "set_xg",
    "header_xg": "header_xg",
}

# Fixed domain shrinkage priors per 90 (or per team-attack unit for shares)
# so low-minute players do not produce extreme noisy ratios. Zero test-set leakage.
SHRINK_K = 4.0
SHARE_PRIORS = {
    "g": 0.08, "a": 0.06, "xg": 0.08, "xa": 0.06,
    "open_xg": 0.06, "set_xg": 0.02, "header_xg": 0.015,
}
RATE_PRIORS = {
    "cbit": 4.5, "recoveries": 4.0, "saves": 0.3, "ex_bps": 12.0,
    "def_hit": 0.15, "mid_hit": 0.12,
}
# Pass priors for pass_history: the position means of 2019-20 (before every row here), from the FotMob
# match pages and the vaastav 2019-20 positions, FotMob minutes > 0.
# Per 90 (acc_passes, pass_att, final_third, crosses), per match (pass_bps), or ratios (pass_pct, pass_share).
PASS_PRIORS = {
    "acc_passes": {"GK": 16.4, "DEF": 39.3, "MID": 36.7, "FWD": 16.4},
    "pass_att": {"GK": 26.9, "DEF": 48.5, "MID": 44.3, "FWD": 22.8},
    "pass_pct": {"GK": 0.61, "DEF": 0.81, "MID": 0.83, "FWD": 0.72},
    "pass_bps": {"GK": 0.45, "DEF": 2.27, "MID": 1.77, "FWD": 0.21},
    "pass_share": {"GK": 0.059, "DEF": 0.107, "MID": 0.095, "FWD": 0.051},
    "final_third": {"GK": 3.3, "DEF": 4.5, "MID": 4.2, "FWD": 1.8},
    "crosses": {"GK": 0.0, "DEF": 0.38, "MID": 0.55, "FWD": 0.14},
}
TEAM_PASSES_PRIOR = 457.5  # the mean team passes in a match, 2019-20
# The live download saves a FotMob match page fetch.MATCH_AGE (3 days) after the FotMob kickoff. The pass
# inputs use a match only from then ("pass_ready", extract_fotmob), so the backtest sees what the live run sees.

# Official FPL BPS points by position for goals and clean sheets.
BPS_GOAL = {"GK": 12.0, "DEF": 12.0, "MID": 18.0, "FWD": 24.0}
BPS_CS = {"GK": 12.0, "DEF": 12.0, "MID": 0.0, "FWD": 0.0}

# Dixon-Coles low-score correlation constant (standard PL literature value, fixed).
DC_RHO = -0.06
POIS_MAX = 14
_GOAL_GRID = np.arange(POIS_MAX + 1)
_DIFF_GRID = _GOAL_GRID[:, None] - _GOAL_GRID[None, :]
_SUM_GRID = _GOAL_GRID[:, None] + _GOAL_GRID[None, :]
_CONCEDED_PAIRS = np.floor(_GOAL_GRID / 2.0)

EXP_BACK_RE = re.compile(r"Expected back\s+(\d{1,2})\s+([A-Za-z]{3})", re.IGNORECASE)
MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

# Open-play shot situations in FotMob shotmap (FastBreak is open play, not set piece).
OPEN_PLAY_SITUATIONS = {"RegularPlay", "FastBreak"}


def conservative_odds_time(start):
    """Conservative upper bound on when football-data collects opening odds (17:00 UTC Fri/Tue).

    football-data collects weekend opening odds on Friday afternoon and midweek odds
    on Tuesday afternoon. Using 17:00 UTC prevents admitting odds whose collection
    window overlaps an earlier gameweek deadline.
    """
    back = (start.weekday() - 1) % 7 if start.weekday() in (1, 2, 3) else (start.weekday() - 4) % 7
    return (start - timedelta(days=back)).replace(hour=17, minute=0, second=0)


def fixture_table(seasons, real_deadlines=None):
    """Return match_ids filtered to seasons with ready = kickoff + 2h and strict GW deadlines.

    When real FPL deadlines from pre-deadline fplcache snapshots are available, use
    min(inferred_deadline, real_fpl_deadline) so the cutoff never runs past the real deadline.
    """
    f = pd.read_csv(Path(build.OUT) / "match_ids.csv")
    f = f.loc[f["season"].isin(seasons)].rename(columns={"fpl_fixture": "fixture"}).copy()
    f["kickoff"] = pd.to_datetime(f["kickoff"], utc=True)
    f["ready"] = f["kickoff"] + features.MATCH
    deadlines = f.groupby(["season", "gw"])["kickoff"].min().sub(features.DEADLINE)
    if real_deadlines:
        dl_dict = deadlines.to_dict()
        for key, real_dl in real_deadlines.items():
            if key in dl_dict and real_dl < dl_dict[key]:
                dl_dict[key] = real_dl
        deadlines = pd.Series(dl_dict, name="deadline")
        deadlines.index = pd.MultiIndex.from_tuples(deadlines.index, names=["season", "gw"])
    else:
        deadlines = deadlines.rename("deadline")
    return f, deadlines


# ---------------------------------------------------------------------------
# Part 1: Joint Dixon-Coles opening market odds (1X2 + O/U 2.5 + Asian Handicap)
# ---------------------------------------------------------------------------

def _poisson_vec(lam):
    lam = max(float(lam), 1e-4)
    p = np.empty(POIS_MAX + 1, dtype=float)
    p[0] = math.exp(-lam)
    for k in range(1, POIS_MAX + 1):
        p[k] = p[k - 1] * lam / k
    s = p.sum()
    return p / s if s > 0 else p


def _dc_matrix(lh, la, rho=DC_RHO):
    ph = _poisson_vec(lh)
    pa = _poisson_vec(la)
    mat = np.outer(ph, pa)
    r_lo = -min(1.0 / max(lh, 1e-6), 1.0 / max(la, 1e-6)) * 0.95
    r_hi = min(1.0, 1.0 / max(lh * la, 1e-6)) * 0.95
    r = min(max(rho, r_lo), r_hi)
    mat[0, 0] *= (1.0 - lh * la * r)
    mat[1, 0] *= (1.0 + la * r)
    mat[0, 1] *= (1.0 + lh * r)
    mat[1, 1] *= (1.0 - r)
    mat = np.maximum(mat, 0.0)
    total = mat.sum()
    return mat / total if total > 0 else mat


def _ah_fair_home(mat, line):
    """Exact fair home win probability for an Asian handicap line (supports .25/.75)."""
    rem = abs(line * 4.0 - round(line * 4.0))
    if rem > 1e-6:
        return None
    q = int(round(line * 4.0))
    lines = (line - 0.25, line + 0.25) if q % 2 != 0 else (line,)
    p_win = 0.0
    p_push = 0.0
    for lv in lines:
        val = _DIFF_GRID + lv
        p_win += float(mat[val > 1e-9].sum())
        p_push += float(mat[np.abs(val) <= 1e-9].sum())
    p_win /= len(lines)
    p_push /= len(lines)
    denom = 1.0 - p_push
    return p_win / denom if denom > 1e-9 else 0.5


def _fit_dc_market(hda, over, ah_line, ah_prob):
    """Fit Dixon-Coles (lam_h, lam_a) jointly to opening 1X2, O/U 2.5, and Asian Handicap."""
    if not hda or not over:
        return None

    def loss(x):
        lh, la = math.exp(x[0]), math.exp(x[1])
        mat = _dc_matrix(lh, la)
        p_h = float(mat[_DIFF_GRID > 0].sum())
        p_d = float(mat[_DIFF_GRID == 0].sum())
        p_a = float(mat[_DIFF_GRID < 0].sum())
        p_o25 = float(mat[_SUM_GRID >= 3].sum())
        err = (
            (p_h - hda[0]) ** 2 + (p_d - hda[1]) ** 2 + (p_a - hda[2]) ** 2
            + 2.0 * (p_o25 - over[0]) ** 2
        )
        if ah_line is not None and ah_prob is not None:
            p_ah = _ah_fair_home(mat, ah_line)
            if p_ah is not None:
                err += 2.5 * (p_ah - ah_prob) ** 2
        return err

    res = minimize(
        loss,
        x0=np.array([math.log(1.45), math.log(1.20)]),
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 250},
    )
    lh = math.exp(float(np.clip(res.x[0], -2.5, 2.0)))
    la = math.exp(float(np.clip(res.x[1], -2.5, 2.0)))
    mat = _dc_matrix(lh, la)
    p_home_cs = float(mat[:, 0].sum())
    p_away_cs = float(mat[0, :].sum())
    home_conc_pairs = float((mat.sum(axis=0) * _CONCEDED_PAIRS).sum())
    away_conc_pairs = float((mat.sum(axis=1) * _CONCEDED_PAIRS).sum())
    return {
        "lh": lh, "la": la,
        "home_cs": p_home_cs, "away_cs": p_away_cs,
        "home_conc_pairs": home_conc_pairs, "away_conc_pairs": away_conc_pairs,
        "ah_line": ah_line,
    }


def load_opening_dc_odds(fixtures, deadlines):
    """Build per-(season, fixture, team) Dixon-Coles market features strictly pre-deadline."""
    raw_odds = {}
    with open(build.OLD_ODDS, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["league"] != "PremierLeague":
                continue
            season = r["season"].replace("/", "-")
            if season not in SEASONS:
                continue
            home = features.fd_team(r["home_team_name"])
            away = features.fd_team(r["away_team_name"])
            raw_odds[(season, home, away)] = r
    if FINAL_SEASON in SEASONS:
        # 2026-27 is not in footP: read the newest football-data E0.csv (the same source and the same sign of AHh).
        path = build.latest(str(ROOT / "data" / "raw" / "football_data" / FINAL_SEASON / "*" / "E0.csv"))
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
            for r in csv.DictReader(f):
                if r.get("HomeTeam"):
                    row = {ours: r.get(theirs, "") for ours, theirs in E0_ODDS.items()}
                    raw_odds[(FINAL_SEASON, features.fd_team(r["HomeTeam"].strip()),
                              features.fd_team(r["AwayTeam"].strip()))] = row

    def get_probs(row, keys):
        for prefix in ("avg_open", "b365_open"):
            vals = [features.num(row.get(f"{prefix}_{k}")) for k in keys]
            p = features.power_probs(vals)
            if p is not None:
                return p
        return None

    dl_map = deadlines.to_dict()
    out_rows = []
    for f in fixtures.itertuples():
        if pd.isna(f.kickoff):
            continue
        season = f.season
        home = build.TEAM_NAMES.get(f.home, f.home)
        away = build.TEAM_NAMES.get(f.away, f.away)
        dl = dl_map.get((season, f.gw))
        if dl is None:
            continue
        start_dt = f.kickoff.to_pydatetime()
        dl_dt = dl.to_pydatetime()
        # Conservative opening-odds cutoff strictly before the deadline.
        if conservative_odds_time(start_dt) > dl_dt:
            continue
        row = raw_odds.get((season, home, away))
        if row is None:
            continue
        hda = get_probs(row, ("home_odds", "draw_odds", "away_odds"))
        over = get_probs(row, ("over25_odds", "under25_odds"))
        ah_line = features.num(row.get("ah_open_line"))
        ah_probs = get_probs(row, ("ah_home_odds", "ah_away_odds"))
        ah_prob = ah_probs[0] if ah_probs is not None else None
        fit = _fit_dc_market(hda, over, ah_line, ah_prob)
        if fit is None:
            continue
        out_rows.append((
            season, f.fixture, home,
            fit["lh"], fit["la"], fit["home_cs"], fit["home_conc_pairs"],
            (-fit["ah_line"] if fit["ah_line"] is not None else np.nan), 1.0,
        ))
        out_rows.append((
            season, f.fixture, away,
            fit["la"], fit["lh"], fit["away_cs"], fit["away_conc_pairs"],
            (fit["ah_line"] if fit["ah_line"] is not None else np.nan), 1.0,
        ))
    cols = [
        *TEAM_KEY, "mkt_dc_attack", "mkt_dc_against", "mkt_dc_cs",
        "mkt_dc_conc_pairs", "mkt_ah_team", "mkt_has_odds",
    ]
    return pd.DataFrame(out_rows, columns=cols)


# ---------------------------------------------------------------------------
# Part 2: Pre-deadline fplcache parsed news intelligence & real FPL deadlines
# ---------------------------------------------------------------------------

def _norm_name(text):
    """Normalize a player name to lowercase ASCII letters and single spaces."""
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    return " ".join(re.sub(r"[^a-z ]", " ", s).split())


def _opt_float(val, scale=1.0):
    if val is None or val == "":
        return np.nan
    try:
        return float(val) * scale
    except (TypeError, ValueError):
        return np.nan


def load_fplcache_news_intel(seasons):
    """Parse strictly pre-deadline fplcache snapshots.

    Returns:
      news_df        per-(season, gw, code) parsed news intelligence, price/form momentum,
                     pre-deadline alt_name, and fc_in_snapshot flag
      real_deadlines {(season, gw): UTC Timestamp} from official FPL API snapshots
    """
    raw_dir = ROOT / "data" / "raw" / "fplcache"
    cols = [
        "season", "gw", "code", "fc_in_snapshot", "fc_team",
        "fc_news_has_text", "fc_news_loan_out", "fc_news_suspended",
        "fc_news_illness_knock", "fc_news_muscle_joint", "fc_expected_back_dt",
        "fc_cost_change_start", "fc_cost_change_event", "fc_form", "fc_alt_name",
    ]
    if not raw_dir.exists():
        df = pd.DataFrame(columns=cols)
        df["fc_expected_back_dt"] = pd.to_datetime(df["fc_expected_back_dt"], utc=True)
        return df, {}

    # Read inferred deadlines first only to cross-check snapshot timestamps.
    f0, inferred_dl = fixture_table(seasons)
    dl_map = inferred_dl.to_dict()

    rows = []
    real_deadlines = {}
    for (season, gw), inf_dl in sorted(dl_map.items()):
        if season not in SEASONS:
            continue
        files = glob.glob(str(raw_dir / season / f"GW{int(gw):02d}_*.json.xz"))
        if not files:
            continue
        m = FC_FILE.search(files[0])
        if not m:
            continue
        taken = pd.to_datetime(m.group(2), format="%Y%m%d_%H%M", utc=True)
        with lzma.open(files[0]) as f:
            data = json.load(f)
        real_list = [pd.to_datetime(e["deadline_time"], utc=True) for e in data["events"] if e["id"] == int(gw)]
        if len(real_list) != 1:
            continue
        real_dl = real_list[0]
        # Snapshot must be strictly before BOTH the real FPL deadline and the inferred deadline,
        # and not older than FC_MAX_AGE (3 days).
        if taken >= real_dl or taken >= inf_dl or (real_dl - taken) > FC_MAX_AGE:
            continue
        real_deadlines[(season, int(gw))] = real_dl
        team_map = {
            int(t["id"]): build.TEAM_NAMES.get(t["name"], t["name"])
            for t in (data.get("teams") or [])
        }
        taken_dt = taken.to_pydatetime()
        for e in data["elements"]:
            txt = (e.get("news") or "").strip()
            low = txt.lower()
            # Strip 'expected back ...' before injury keyword check so 'back' is never misread as back injury.
            low_no_exp = EXP_BACK_RE.sub("", low)
            has_text = 1.0 if txt else 0.0
            loan_out = 1.0 if any(w in low for w in ("loan", "permanently", "left the club", "contract", "transferred")) else 0.0
            suspended = 1.0 if "suspend" in low else 0.0
            illness_knock = 1.0 if any(w in low_no_exp for w in ("illness", "knock", "personal", "virus", "cold", "flu", "lack of match")) else 0.0
            muscle_joint = 1.0 if any(
                w in low_no_exp for w in (
                    "hamstring", "calf", "thigh", "groin", "muscle", "knee", "ankle",
                    "foot", "hip", "back injury", "lower back", "shoulder", "acl", "achilles", "surgery",
                )
            ) else 0.0

            back_dt = pd.NaT
            bm = EXP_BACK_RE.search(txt)
            if bm:
                day = int(bm.group(1))
                mon = MONTHS.get(bm.group(2).lower())
                if mon:
                    best = None
                    best_dist = 1e9
                    for yr in (taken_dt.year - 1, taken_dt.year, taken_dt.year + 1):
                        try:
                            cand = datetime(yr, mon, day, 12, 0, tzinfo=timezone.utc)
                        except ValueError:
                            continue
                        diff = (cand - taken_dt).total_seconds() / 86400.0
                        if -60.0 <= diff <= 300.0 and abs(diff) < best_dist:
                            best_dist = abs(diff)
                            best = cand
                    if best is not None:
                        back_dt = pd.Timestamp(best)

            fn = _norm_name(e.get("first_name"))
            sn_toks = set(_norm_name(e.get("second_name")).split())
            wn_toks = _norm_name(e.get("web_name")).split()
            alt_name = ""
            if fn and wn_toks:
                if len(wn_toks) == 1 and len(wn_toks[0]) >= 4 and wn_toks[0] in sn_toks:
                    alt_name = f"{fn} {wn_toks[0]}"
                elif len(wn_toks) == 2 and len(wn_toks[0]) == 1 and len(wn_toks[1]) >= 4 and wn_toks[1] in sn_toks:
                    alt_name = f"{fn} {wn_toks[1]}"

            team_id = e.get("team")
            fc_team = team_map.get(int(team_id)) if team_id is not None else np.nan

            rows.append((
                season, int(gw), int(e["code"]), 1.0, fc_team,
                has_text, loan_out, suspended, illness_knock, muscle_joint, back_dt,
                _opt_float(e.get("cost_change_start"), 0.1),
                _opt_float(e.get("cost_change_event"), 0.1),
                _opt_float(e.get("form"), 1.0),
                alt_name,
            ))

    df = pd.DataFrame(rows, columns=cols)
    df["fc_expected_back_dt"] = pd.to_datetime(df["fc_expected_back_dt"], utc=True)
    return df.drop_duplicates(["season", "gw", "code"]), real_deadlines


def load_transfermarkt_features(query):
    """Build strictly causal pre-deadline Transfermarkt market value, momentum, age, and height.

    Matching uses only immutable player names (FPL name + pre-deadline fplcache alt name)
    and season-local FPL position against the full unfiltered Transfermarkt registry,
    with zero use of mutable post-deadline fields (current_club, last_season, latest value).
    Valuation timestamps are shifted forward by +1 day before strict merge_asof (< deadline)
    so only valuations dated strictly on an earlier calendar day than the deadline can match.
    """
    out_cols = ["tm_log_val", "tm_val_chg_1y", "tm_age", "tm_height"]
    p_path = TM_DIR / "players.csv.gz"
    v_path = TM_DIR / "player_valuations.csv.gz"
    if not p_path.exists() or not v_path.exists():
        return pd.DataFrame(np.nan, index=query.index, columns=out_cols)

    tm_p = pd.read_csv(
        p_path,
        usecols=["player_id", "name", "position", "date_of_birth", "height_in_cm"],
    )
    tm_p["n"] = tm_p["name"].map(_norm_name)
    tm_p["fpl_pos"] = tm_p["position"].map({
        "Goalkeeper": "GK", "Defender": "DEF", "Midfield": "MID", "Attack": "FWD",
    })
    tm_p["dob"] = pd.to_datetime(tm_p["date_of_birth"], errors="coerce", utc=True)
    tm_p["height_in_cm"] = pd.to_numeric(tm_p["height_in_cm"], errors="coerce")

    def _tm_pos_compatible(fpl_pos, tm_pos):
        if pd.isna(tm_pos):
            return True
        if pd.isna(fpl_pos):
            return False
        if fpl_pos == tm_pos:
            return True
        return {fpl_pos, tm_pos} <= {"MID", "FWD"}

    c1 = tm_p.groupby("n").size()
    uniq_n_df = tm_p.loc[tm_p["n"].isin(c1[c1 == 1].index)]
    uniq_n = {
        r.n: (r.player_id, r.fpl_pos)
        for r in uniq_n_df[["n", "player_id", "fpl_pos"]].itertuples(index=False)
    }
    c2 = tm_p.groupby(["n", "fpl_pos"]).size()
    uniq_np_df = tm_p.merge(c2[c2 == 1].reset_index()[["n", "fpl_pos"]], on=["n", "fpl_pos"])
    uniq_np = uniq_np_df.set_index(["n", "fpl_pos"])["player_id"].to_dict()

    n_fpl = query["name"].map(_norm_name)
    n_alt = query["fc_alt_name"].fillna("")
    pos = query["position"]

    tm_ids = np.full(len(query), np.nan, dtype=float)
    for i, (nf, na, p) in enumerate(zip(n_fpl, n_alt, pos)):
        pid = None
        if nf:
            cand = uniq_n.get(nf)
            if cand is not None and _tm_pos_compatible(p, cand[1]):
                pid = cand[0]
            if pid is None:
                pid = uniq_np.get((nf, p))
        if pid is None and na:
            cand = uniq_n.get(na)
            if cand is not None and _tm_pos_compatible(p, cand[1]):
                pid = cand[0]
            if pid is None:
                pid = uniq_np.get((na, p))
        if pid is not None:
            tm_ids[i] = float(pid)

    meta = tm_p.set_index("player_id")[["dob", "height_in_cm"]]
    q_tm = pd.DataFrame({
        "row": query.index,
        "tm_id": tm_ids,
        "deadline": query["deadline"].to_numpy(),
    })
    matched = q_tm.dropna(subset=["tm_id"]).copy()
    out = pd.DataFrame(np.nan, index=query.index, columns=out_cols)
    if matched.empty:
        return out
    matched["tm_id"] = matched["tm_id"].astype(np.int64)
    matched["deadline"] = pd.to_datetime(matched["deadline"], utc=True)
    matched["dob"] = matched["tm_id"].map(meta["dob"])
    matched["tm_height"] = matched["tm_id"].map(meta["height_in_cm"])
    matched["tm_age"] = (matched["deadline"] - matched["dob"]).dt.total_seconds() / (365.25 * 86400.0)
    matched.loc[(matched["tm_age"] < 15.0) | (matched["tm_age"] > 45.0), "tm_age"] = np.nan

    tm_v = pd.read_csv(v_path, usecols=["player_id", "date", "market_value_in_eur"])
    tm_v = tm_v.rename(columns={"player_id": "tm_id"})
    tm_v["tm_id"] = tm_v["tm_id"].astype(np.int64)
    # Shift date-only valuations forward by +1 day so allow_exact_matches=False guarantees
    # valuation calendar date is strictly earlier than the deadline date (no intraday ambiguity).
    tm_v["val_ready"] = pd.to_datetime(tm_v["date"], errors="coerce", utc=True) + timedelta(days=1)
    tm_v["val"] = pd.to_numeric(tm_v["market_value_in_eur"], errors="coerce")
    tm_v = (
        tm_v.dropna(subset=["val_ready", "val"])
        .sort_values("val_ready", kind="stable")
        .drop_duplicates(["tm_id", "val_ready"], keep="last")
    )

    left_now = matched[["row", "tm_id", "deadline"]].sort_values("deadline", kind="stable")
    val_now = pd.merge_asof(
        left_now, tm_v[["tm_id", "val_ready", "val"]],
        left_on="deadline", right_on="val_ready",
        by="tm_id", allow_exact_matches=False,
    ).set_index("row")["val"]

    left_1y = matched[["row", "tm_id", "deadline"]].copy()
    left_1y["deadline_1y"] = left_1y["deadline"] - timedelta(days=365)
    left_1y = left_1y.sort_values("deadline_1y", kind="stable")
    val_1y = pd.merge_asof(
        left_1y, tm_v[["tm_id", "val_ready", "val"]],
        left_on="deadline_1y", right_on="val_ready",
        by="tm_id", allow_exact_matches=False,
    ).set_index("row")["val"]

    out.loc[matched["row"], "tm_age"] = matched["tm_age"].to_numpy()
    out.loc[matched["row"], "tm_height"] = matched["tm_height"].to_numpy()
    log_now = np.log1p(val_now.clip(lower=0.0) / 1e6)
    log_1y = np.log1p(val_1y.clip(lower=0.0) / 1e6)
    out.loc[log_now.index, "tm_log_val"] = log_now.to_numpy()
    out.loc[log_now.index, "tm_val_chg_1y"] = (log_now - log_1y).to_numpy()
    return out


# ---------------------------------------------------------------------------
# Part 3: FotMob match internals (lineups, coach, shot types, team style stats)
# ---------------------------------------------------------------------------

def _extract_team_stats(content):
    """Extract (home, away) tuples of key team-level match stats from FotMob content."""
    want = {
        "BallPossesion": "poss",
        "expected_goals_open_play": "xg_open",
        "expected_goals_set_play": "xg_set",
        "big_chance": "big_chances",
        "touches_opp_box": "touches_box",
        "ShotsOnTarget": "sot",
        "corners": "corners",
        "keeper_saves": "keeper_saves",
        "shots_inside_box": "shots_box",
        "passes": "passes",
        "opposition_half_passes": "opp_half",
        "own_half_passes": "own_half",
    }
    out = {}
    periods = ((content.get("stats") or {}).get("Periods") or {}).get("All") or {}
    for group in periods.get("stats") or []:
        for item in group.get("stats") or []:
            k = item.get("key")
            if k in want and want[k] not in out:
                vals = item.get("stats")
                if isinstance(vals, list) and len(vals) == 2 and vals[0] is not None and vals[1] is not None:
                    try:
                        out[want[k]] = (float(vals[0]), float(vals[1]))
                    except (TypeError, ValueError):
                        pass
    return out


# Team stats read from each FotMob match page (tm_<stat>_for / tm_<stat>_ag).
# opp_half + own_half = the accurate passes of the team. The pass stats use "pass_ready" (matchup_history).
TEAM_PASS_STATS = ("passes", "opp_half", "own_half")
TEAM_STATS = ("poss", "xg_open", "xg_set", "big_chances", "touches_box", "sot", "corners", "keeper_saves",
              "shots_box", *TEAM_PASS_STATS)


def _player_pass_stats(stats):
    """(accurate passes, attempted passes, passes into final third, accurate crosses, has data) of one player.

    FotMob leaves out a count of 0 (final third, crosses), so a missing count is 0 when the player has a stat
    block with minutes and passes. Without that block all values are missing and "has data" is 0.
    """
    found = {}
    for group in stats.get("stats") or []:
        for item in (group.get("stats") or {}).values():
            key = item.get("key")
            if key and key not in found:
                found[key] = item.get("stat") or {}
    passes = found.get("accurate_passes") or {}
    if "minutes_played" not in found or passes.get("value") is None or passes.get("total") is None:
        return np.nan, np.nan, np.nan, np.nan, 0
    third = (found.get("passes_into_final_third") or {}).get("value") or 0
    crosses = (found.get("accurate_crosses") or {}).get("value") or 0
    return float(passes["value"]), float(passes["total"]), float(third), float(crosses), 1


def extract_fotmob(fixtures):
    """Read FotMob match pages once: coach, backline, player coordinates, shot types, and team stats."""
    team_rows, player_rows, pass_rows = [], [], []
    # The FotMob fixture-list kickoffs: fetch.ready uses these times for the download rule.
    listed = {}
    for season in fixtures["season"].unique():
        path = fetch.latest_fixtures_path(season)
        if path:
            with open(path, encoding="utf-8") as file:
                listed.update({str(m["id"]): m["status"].get("utcTime") for m in json.load(file)})
    for f in fixtures.itertuples():
        if pd.isna(f.fotmob_match) or pd.isna(f.ready):
            continue
        path = Path(build.RAW) / "fotmob" / "matches" / f.season / f"{int(f.fotmob_match)}.json.gz"
        if not path.exists():
            continue
        with gzip.open(path) as file:
            page = json.load(file)["props"]["pageProps"]
        contents = page["content"]
        lineup = contents.get("lineup") or {}
        box = {p["id"]: p.get("optaId") for p in (contents.get("playerStats") or {}).values()}
        # The later of the fixture-list and the match-page kickoff (they can differ by a second).
        times = [listed.get(str(int(f.fotmob_match))), ((page.get("header") or {}).get("status") or {}).get("utcTime")]
        times = [pd.Timestamp(t) for t in times if t]
        pass_ready = max(times) + fetch.MATCH_AGE if times else pd.NaT
        # Pass stats of every player in playerStats (some players are not in the lineup lists).
        for p in (contents.get("playerStats") or {}).values():
            code = p.get("optaId")
            if code and int(code):
                pass_rows.append((f.season, f.fixture, int(code), pass_ready, *_player_pass_stats(p)))
        shot_map = contents.get("shotmap") or {}
        # Per-player shot xG split: [open_play, set_piece, header]
        shots = {}
        for shot in shot_map.get("shots") or []:
            if shot.get("isOwnGoal"):
                continue
            xg = float(shot.get("expectedGoals") or 0.0)
            sit = shot.get("situation")
            if sit == "Penalty":
                continue
            pid = shot.get("playerId")
            if pid is None:
                continue
            grp = shots.setdefault(pid, [0.0, 0.0, 0.0])
            if sit in OPEN_PLAY_SITUATIONS:
                grp[0] += xg
            else:
                grp[1] += xg
            if shot.get("shotType") == "Header":
                grp[2] += xg

        tstats = _extract_team_stats(contents)
        home_name = build.TEAM_NAMES.get(f.home, f.home)
        away_name = build.TEAM_NAMES.get(f.away, f.away)
        for idx, (side, team, opp) in enumerate((("homeTeam", home_name, away_name), ("awayTeam", away_name, home_name))):
            info = lineup.get(side) or {}
            if not info.get("starters"):
                continue
            coach = (info.get("coach") or {}).get("id")
            formation = info.get("formation")
            first = formation.split("-")[0] if isinstance(formation, str) else ""
            backline = int(first) if first.isdecimal() else np.nan
            o_idx = 1 - idx
            row = [f.season, f.fixture, team, opp, coach, backline, pass_ready]
            for stat in TEAM_STATS:
                vals = tstats.get(stat)
                row.append(vals[idx] if vals is not None else np.nan)
                row.append(vals[o_idx] if vals is not None else np.nan)
            team_rows.append(tuple(row))

            for p in info.get("starters", []) + info.get("subs", []):
                code = box.get(p["id"])
                if not code or not int(code):
                    continue
                v = p.get("verticalLayout") or {}
                events = (p.get("performance") or {}).get("substitutionEvents") or []
                hurt = any(e.get("type") == "subOut" and "injury" in (e.get("reason") or "").lower() for e in events)
                xg_open, xg_set, xg_head = shots.get(p["id"], (0.0, 0.0, 0.0))
                player_rows.append((
                    f.season, f.fixture, int(code),
                    v.get("y"), v.get("x"), int(hurt), xg_open, xg_set, xg_head,
                ))

    tcols = [*TEAM_KEY, "opponent", "coach", "backline", "pass_ready"]
    for stat in TEAM_STATS:
        tcols.extend([f"tm_{stat}_for", f"tm_{stat}_ag"])
    teams = pd.DataFrame(team_rows, columns=tcols).drop_duplicates(TEAM_KEY)
    pcols = [*MATCH_KEY, "code", "depth", "width", "hurt", "open_xg", "set_xg", "header_xg"]
    players = pd.DataFrame(player_rows, columns=pcols).drop_duplicates([*MATCH_KEY, "code"])
    passes = pd.DataFrame(pass_rows, columns=[*MATCH_KEY, "code", "pass_ready", "pass_acc", "pass_att",
                                              "final_third", "cross_acc", "has_pass"])
    passes = passes.drop_duplicates([*MATCH_KEY, "code"])
    players = players.merge(passes, on=[*MATCH_KEY, "code"], how="outer", validate="one_to_one")
    return teams, players


# ---------------------------------------------------------------------------
# Part 4: Strictly causal lookup & EWMA helpers
# ---------------------------------------------------------------------------

def lookup(query, history, keys, fields, right_keys=None):
    """Find the last record strictly with ready < deadline."""
    rkeys = keys if right_keys is None else right_keys
    left = query[[*keys, "deadline"]].reset_index(names="row").sort_values("deadline", kind="stable")
    right = history[[*rkeys, "ready", *fields]].dropna(subset=[*rkeys, "ready"]).sort_values("ready", kind="stable")
    valid = left[keys].notna().all(axis=1)
    found = pd.merge_asof(
        left[valid], right,
        left_on="deadline", right_on="ready",
        left_by=keys, right_by=rkeys,
        allow_exact_matches=False,
    )
    return found.set_index("row")[[*fields, "ready"]].reindex(query.index)


def smooth(rows, keys, columns, half):
    return rows.groupby(keys, observed=True)[columns].ewm(halflife=half).mean().droplevel(
        list(range(len(keys)))
    ).reindex(rows.index)


def decayed_sum_by_group(df, key_col, value_cols, half):
    """Compute causal exponentially decayed sums sum_{j<=i} decay^(i-j) * x_j per group."""
    decay = 0.5 ** (1.0 / half)
    out = np.zeros((len(df), len(value_cols)), dtype=float)
    vals = df[value_cols].fillna(0.0).to_numpy(dtype=float)
    keys = df[key_col].to_numpy()
    state = {}
    for i in range(len(df)):
        k = keys[i]
        prev = state.get(k)
        cur = vals[i] if prev is None else prev * decay + vals[i]
        state[k] = cur
        out[i] = cur
    return pd.DataFrame(out, index=df.index, columns=value_cols)


# ---------------------------------------------------------------------------
# Part 5: Feature builders
# ---------------------------------------------------------------------------

def minutes_history(query, past):
    p = past.sort_values("ready", kind="stable").copy()
    p["played"] = p["minutes"].gt(0).astype(float)
    p["full"] = p["minutes"].ge(60).astype(float)
    p["start"] = p["fm_started"].eq(True).astype(float)
    p["cameo"] = (p["played"].eq(1) & p["start"].eq(0)).astype(float)
    p["picked"] = p["fm_in_squad"].eq(True).astype(float)
    was = p.groupby("code", sort=False)["team"].shift()
    p["changed_team"] = was.notna() & was.ne(p["team"])
    p["last_team_move"] = p["ready"].where(p["changed_team"]).groupby(p["code"]).ffill()
    p["last_injury_exit"] = p["ready"].where(p["hurt"].eq(1)).groupby(p["code"]).ffill()
    p["last_play"] = p["ready"].where(p["played"].eq(1)).groupby(p["code"]).ffill()
    # Cumulative played share and yellow cards strictly within the current season (keyed on season + code)
    p["season_n"] = p.groupby(["season", "code"], observed=True).cumcount() + 1
    p["season_played_share"] = p.groupby(["season", "code"], observed=True)["played"].cumsum() / p["season_n"]
    p["season_yellows"] = p["yellow_cards"].fillna(0.0).groupby([p["season"], p["code"]], observed=True).cumsum()
    # Cumulative career minutes & starts for exact causal 14-day workload
    p["cum_min"] = p["minutes"].fillna(0.0).groupby(p["code"], sort=False).cumsum()
    p["cum_starts"] = p.groupby("code", sort=False)["start"].cumsum()

    fields = ["start", "full", "minutes", "played", "cameo", "picked"]
    pieces = []
    for period in (2, 12):
        rolled = smooth(p, ["code"], fields, period).add_prefix(f"mins{period}_")
        pieces.append(rolled)
    long = pd.concat(pieces, axis=1)
    kept = [*long, "last_team_move", "last_injury_exit", "last_play", "cum_min", "cum_starts"]
    found = lookup(query, pd.concat([p, long], axis=1), ["code"], kept)
    out = found.drop(columns=["ready", "last_team_move", "last_injury_exit", "last_play", "cum_min", "cum_starts"])
    for col in ("last_team_move", "last_injury_exit", "last_play"):
        out[f"days_{col}"] = (query["deadline"] - found[col]).dt.total_seconds().div(86400.0).clip(upper=365.0)

    # Exact causal 14-day player workload: matches with (deadline - 14d) <= ready < deadline
    q_14d = query[["code", "deadline"]].copy()
    q_14d["deadline"] = q_14d["deadline"] - timedelta(days=14)
    p_cum = p[["code", "ready", "cum_min", "cum_starts"]].drop_duplicates(["code", "ready"], keep="last")
    found_14d = lookup(q_14d, p_cum, ["code"], ["cum_min", "cum_starts"])
    out["p_min_14d"] = (found["cum_min"].fillna(0.0) - found_14d["cum_min"].fillna(0.0)).clip(lower=0.0)
    out["p_starts_14d"] = (found["cum_starts"].fillna(0.0) - found_14d["cum_starts"].fillna(0.0)).clip(lower=0.0)

    # Same-season played share and yellow-card suspension proximity (5 in club's first 19 PL matches, 10 in first 32)
    season_read = lookup(query, p, ["season", "code"], ["season_played_share", "season_yellows"]).drop(columns="ready")
    out["season_played_share"] = season_read["season_played_share"]
    sy = season_read["season_yellows"].fillna(0.0)
    out["p_season_yellows"] = sy
    club_matches = (
        p[[*MATCH_KEY, "team", "ready"]]
        .drop_duplicates([*MATCH_KEY, "team"])
        .sort_values("ready", kind="stable")
        .copy()
    )
    club_matches["club_played_n"] = club_matches.groupby(["season", "team"], observed=True).cumcount() + 1
    club_played_n = lookup(query, club_matches, ["season", "team"], ["club_played_n"])["club_played_n"].fillna(0)
    out["p_one_from_ban"] = (((club_played_n < 19) & sy.eq(4)) | ((club_played_n < 32) & sy.eq(9))).astype(float)

    # Causal season price rise and 1-GW ownership velocity (strictly from ready < deadline)
    p_mkt = p.dropna(subset=["m_price"]).copy()
    p_mkt["first_season_price"] = p_mkt.groupby(["season", "code"], observed=True)["m_price"].transform("first")
    mkt_read = lookup(query, p_mkt, ["season", "code"], ["first_season_price", "m_ownership"]).drop(columns="ready")
    out["price_change_season"] = (query["m_price"] - mkt_read["first_season_price"]).fillna(0.0)
    out["own_change_1gw"] = (query["m_ownership"] - mkt_read["m_ownership"]).fillna(0.0)

    # Conditional duration when starting vs when coming off the bench
    starts_only = p.loc[p["start"].eq(1)].copy()
    st_roll = smooth(starts_only, ["code"], ["minutes", "full"], 5).rename(
        columns={"minutes": "start_min_ewm", "full": "start_full_ewm"}
    )
    out = out.join(lookup(query, pd.concat([starts_only, st_roll], axis=1), ["code"], list(st_roll)).drop(columns="ready"))

    cameos_only = p.loc[p["cameo"].eq(1)].copy()
    cm_roll = smooth(cameos_only, ["code"], ["minutes"], 5).rename(columns={"minutes": "sub_min_ewm"})
    out = out.join(lookup(query, pd.concat([cameos_only, cm_roll], axis=1), ["code"], list(cm_roll)).drop(columns="ready"))

    # Healthy-only playing time (excludes matches where player was flagged injured/doubtful and DNP)
    eligible = p.loc[p["fc_chance"].fillna(100).eq(100) | p["played"].eq(1)].copy()
    h_fields = ["full", "start", "minutes"]
    fit = smooth(eligible, ["code"], h_fields, 5).add_prefix("healthy_")
    out = out.join(lookup(query, pd.concat([eligible, fit], axis=1), ["code"], list(fit)).drop(columns="ready"))

    # Club-specific and Coach-specific playing time
    for keys, source, label in (
        (["team", "code"], p, "club_"),
        (["team", "coach", "code"], p.loc[p["coach"].notna()], "coach_"),
    ):
        c_fields = ["full", "start", "picked"]
        rolled = smooth(source, keys, c_fields, 5).add_prefix(label)
        rolled[label + "n"] = source.groupby(keys, observed=True).cumcount() + 1
        read = lookup(query, pd.concat([source, rolled], axis=1), keys, list(rolled)).drop(columns="ready")
        out = out.join(read)
    return out


def talent_history(query, past):
    p = past.loc[past["minutes"].gt(0) & past["fm_minutes"].notna()].sort_values("ready", kind="stable").copy()
    p["exposure"] = p["minutes"].clip(upper=90) / 90.0
    p["attack_exp"] = p["exposure"] * p["best_attack"].fillna(1.45)
    # Official FPL position-specific BPS subtraction for goals and clean sheets (plus 9 for assists)
    goal_bps = p["position"].map(BPS_GOAL).astype(float).fillna(18.0)
    cs_bps = p["position"].map(BPS_CS).astype(float).fillna(0.0)
    p["ex_bps"] = p["bps"] - goal_bps * p["goals_scored"] - 9.0 * p["assists"] - cs_bps * p["clean_sheets"]
    stat_cols = list(STATS.values()) + ["ex_bps", "exposure", "attack_exp"]

    pieces = []
    for half in (5, 20):
        dsum = decayed_sum_by_group(p, "code", stat_cols, half)
        exp = dsum["exposure"].clip(lower=1e-6)
        aexp = dsum["attack_exp"].clip(lower=1e-6)
        result = {}
        for name, col in STATS.items():
            result[f"talent{half}_{name}"] = dsum[col] / exp
        result[f"talent{half}_ex_bps"] = dsum["ex_bps"] / exp
        if half == 20:
            result["eff_exp20"] = dsum["exposure"]
            result["eff_aexp20"] = dsum["attack_exp"]
            for name, prior in SHARE_PRIORS.items():
                col = STATS[name]
                result[f"share_{name}"] = dsum[col] / aexp
                result[f"shrunk_share_{name}"] = (dsum[col] + SHRINK_K * prior) / (aexp + SHRINK_K)
            for name, prior in RATE_PRIORS.items():
                col = "ex_bps" if name == "ex_bps" else STATS[name]
                result[f"shrunk_{name}"] = (dsum[col] + SHRINK_K * prior) / (exp + SHRINK_K)
        pieces.append(pd.DataFrame(result, index=p.index))

    stats = pd.concat(pieces, axis=1)
    known = lookup(query, pd.concat([p, stats], axis=1), ["code"], list(stats)).drop(columns="ready")

    atk = query["best_attack"].fillna(1.45)
    for name in ("g", "a", "xg", "xa", "open_xg", "set_xg", "header_xg"):
        known[f"match_{name}"] = known[f"share_{name}"] * atk
        known[f"shrunk_match_{name}"] = known[f"shrunk_share_{name}"] * atk

    start = past.loc[past["depth"].notna()].sort_values("ready", kind="stable").copy()
    start["wide_abs"] = (start["width"] - 0.5).abs()
    roles = smooth(start, ["code"], ["depth", "width", "wide_abs"], 5).rename(
        columns={"depth": "role_depth", "width": "role_width", "wide_abs": "role_wide"}
    )
    known = known.join(lookup(query, pd.concat([start, roles], axis=1), ["code"], list(roles)).drop(columns="ready"))
    return known


def pass_bps(accurate, attempted):
    """The FPL pass BPS of one match: 30+ attempted passes at 70/80/90% completion give 2/4/6."""
    pct = accurate / attempted.where(attempted > 0)
    score = np.select([pct >= 0.9, pct >= 0.8, pct >= 0.7], [6.0, 4.0, 2.0], 0.0)
    return pd.Series(np.where(attempted >= 30, score, 0.0), index=accurate.index)


def pass_history(query, past):
    """Player pass inputs from FotMob: a short (half-life 5) and a long (half-life 20) decayed window.

    Only matches with minutes > 0 and a FotMob pass block count, from the FotMob kickoff + fetch.MATCH_AGE.
    Rates are ratios of decayed sums.
    The short inputs are raw. The long inputs are shrunk to the position mean of 2019-20 (PASS_PRIORS)
    with SHRINK_K matches of weight, so players with few minutes stay near the normal value.
      acc_passes   accurate passes per 90
      pass_pct     accurate passes / attempted passes
      pass_bps     FPL pass BPS per match (pass_bps above)
      pass_share   attempted passes / team passes while on the pitch (team passes x minutes / 90)
      final_third  passes into the final third per 90
      crosses      accurate crosses per 90 (long window only: about 0-2 a match)
    """
    p = past.loc[past["minutes"].gt(0) & past["has_pass"].eq(1) & past["pass_ready"].notna()].copy()
    p["ready"] = p["pass_ready"]
    p = p.sort_values("ready", kind="stable")
    p["pass_exp"] = p["minutes"].clip(upper=90) / 90.0
    p["apps"] = 1.0
    p["bps_pass"] = pass_bps(p["pass_acc"], p["pass_att"])
    team_ok = p["team_passes"].gt(0)
    p["share_att"] = p["pass_att"].where(team_ok, 0.0)
    p["team_exp"] = (p["team_passes"] * p["pass_exp"]).where(team_ok, 0.0)
    cols = ["pass_acc", "pass_att", "bps_pass", "final_third", "cross_acc", "share_att", "pass_exp", "apps", "team_exp"]
    prior = {name: p["position"].map(values).astype(float) for name, values in PASS_PRIORS.items()}
    k = SHRINK_K

    pieces = []
    for half in (5, 20):
        s = decayed_sum_by_group(p, "code", cols, half)
        exp, apps = s["pass_exp"], s["apps"]
        if half == 5:
            result = {
                "talent5_acc_passes": s["pass_acc"] / exp,
                "talent5_pass_pct": s["pass_acc"] / s["pass_att"].where(s["pass_att"] > 0),
                "talent5_pass_bps": s["bps_pass"] / apps,
                "talent5_pass_share": s["share_att"] / s["team_exp"].where(s["team_exp"] > 0),
                "talent5_final_third": s["final_third"] / exp,
            }
        else:
            # The prior weight of pass_pct and pass_share is K matches of the position's attempts and team passes.
            att_k = k * prior["pass_att"]
            team_k = k * TEAM_PASSES_PRIOR
            result = {
                "talent20_acc_passes": (s["pass_acc"] + k * prior["acc_passes"]) / (exp + k),
                "talent20_pass_pct": (s["pass_acc"] + att_k * prior["pass_pct"]) / (s["pass_att"] + att_k),
                "talent20_pass_bps": (s["bps_pass"] + k * prior["pass_bps"]) / (apps + k),
                "talent20_pass_share": (s["share_att"] + team_k * prior["pass_share"]) / (s["team_exp"] + team_k),
                "talent20_final_third": (s["final_third"] + k * prior["final_third"]) / (exp + k),
                "talent20_crosses": (s["cross_acc"] + k * prior["crosses"]) / (exp + k),
            }
        pieces.append(pd.DataFrame(result, index=p.index))
    stats = pd.concat(pieces, axis=1)
    return lookup(query, pd.concat([p, stats], axis=1), ["code"], list(stats)).drop(columns="ready")


def matchup_history(query, past, fm_teams, fixtures):
    """Causal team & opponent tactical style stats.

    Player-summed stats (`p_stats`) are accumulated by `team` AGAINST `opponent`:
      - Rolled by `team` and looked up on `query["team"]` -> `club_*` (what club accumulates)
      - Rolled by `opponent` and looked up on `query["opponent"]` -> `opp_*`
        (what opposing teams accumulate AGAINST this opponent: CBIT forced, xG/shots conceded!)
    Team-level FotMob stats (`tm_*_for`, `tm_*_ag`) already carry explicit directional suffixes:
      - Rolled by `team` once and looked up for `query["team"]` (`club_tm_*`) and
        `query["opponent"]` (`opp_tm_*`), so `opp_tm_sot_for` is shots on target created by the
        opponent and `opp_tm_xg_set_ag` is set-piece xG conceded by the opponent.
    """
    p_stats = [
        "cbit", "fm_recoveries", "fm_shots", "fm_shots_on_target", "fm_xg",
        "fm_touches_opp_box", "fm_clearances", "fm_tackles",
    ]
    unique = (
        past.groupby([*MATCH_KEY, "team", "opponent", "ready"], observed=True)[p_stats]
        .sum(min_count=1)
        .reset_index()
    )

    tm_cols = [c for c in fm_teams.columns if c.startswith("tm_")]
    unique = unique.merge(fm_teams[[*TEAM_KEY, *tm_cols]], on=TEAM_KEY, how="left", validate="one_to_one")

    hist = unique.sort_values("ready", kind="stable")

    # Player-summed stats: club perspective (by team) vs opponent-conceded/forced perspective (by opponent)
    club_p_roll = smooth(hist, ["team"], p_stats, 10)
    club_p = lookup(
        query, pd.concat([hist[["team", "ready"]], club_p_roll], axis=1), ["team"], p_stats
    ).drop(columns="ready").add_prefix("club_")

    opp_p_roll = smooth(hist, ["opponent"], p_stats, 10)
    opp_p = lookup(
        query, pd.concat([hist[["opponent", "ready"]], opp_p_roll], axis=1), ["opponent"], p_stats
    ).drop(columns="ready").add_prefix("opp_")

    # Explicit _for / _ag FotMob team stats: roll by team once, look up for club & opponent
    pass_cols = [f"tm_{s}_{side}" for s in TEAM_PASS_STATS for side in ("for", "ag")]
    old_cols = [c for c in tm_cols if c not in pass_cols]
    tm_roll = smooth(hist, ["team"], old_cols, 10)
    hist_tm = pd.concat([hist[["team", "ready"]], tm_roll], axis=1)
    club_tm = lookup(query, hist_tm, ["team"], old_cols).drop(columns="ready").add_prefix("club_")
    opp_tm = lookup(query, hist_tm, ["opponent"], old_cols, right_keys=["team"]).drop(columns="ready").add_prefix("opp_")

    # Team pass stats, from the FotMob kickoff + fetch.MATCH_AGE ("pass_ready"): the long window (half-life 10),
    # a short window (half-life 3) of the opposition-half passes, and the share of the accurate passes played
    # in the opposition half (a ratio of the two decayed means = a ratio of the decayed sums).
    hp = hist.merge(fm_teams[[*TEAM_KEY, "pass_ready"]], on=TEAM_KEY, how="left", validate="one_to_one")
    hp = hp.loc[hp["pass_ready"].notna()].drop(columns="ready").rename(columns={"pass_ready": "ready"})
    hp = hp.sort_values("ready", kind="stable").reset_index(drop=True)
    pass_roll = smooth(hp, ["team"], pass_cols, 10)
    half_cols = ["tm_opp_half_for", "tm_own_half_for"]
    tm3_roll = smooth(hp, ["team"], half_cols, 3).rename(columns=lambda c: c.replace("tm_", "tm3_", 1))
    for roll, pre in ((pass_roll, "tm_"), (tm3_roll, "tm3_")):
        roll[f"{pre}opp_half_share"] = roll[f"{pre}opp_half_for"] / (roll[f"{pre}opp_half_for"] + roll[f"{pre}own_half_for"])
    pass_fields = [*pass_roll, *tm3_roll]
    hist_pass = pd.concat([hp[["team", "ready"]], pass_roll, tm3_roll], axis=1)
    club_pass = lookup(query, hist_pass, ["team"], pass_fields).drop(columns="ready").add_prefix("club_")
    opp_pass = lookup(query, hist_pass, ["opponent"], pass_fields, right_keys=["team"]).drop(columns="ready").add_prefix("opp_")

    return pd.concat([club_p, opp_p, club_tm, opp_tm, club_pass, opp_pass], axis=1)


def context_inputs(rows, extra, in_snapshot, fc_team):
    """Team competition, missing teammates/opponents, BPS/TM ranks, and matchup interactions.

    When a pre-deadline fplcache snapshot exists for a (season, gw), players absent from that
    snapshot (e.g., post-deadline signings added to vaastav afterwards) or belonging to a different
    club at the snapshot (post-deadline club switch) are masked out of all group sums and ranks.
    """
    k = rows[[
        "season", "gw", "fixture", "team", "opponent", "position", "p_start_shape",
        "p_pts_6", "m_price", "m_ownership",
    ]].copy()
    # Identify gameweeks that have a pre-deadline snapshot; mask absent or post-deadline club-switched players.
    in_pool = in_snapshot.fillna(0.0).eq(1.0) & fc_team.eq(rows["team"])
    gw_has_snap = in_snapshot.groupby([k["season"], k["gw"]]).transform("max").fillna(0.0).eq(1.0)
    valid_pool = (~gw_has_snap) | in_pool

    k["available"] = extra["fc_chance"].fillna(100.0) / 100.0
    k["unavailable"] = 1.0 - k["available"]
    k["strong"] = k["p_start_shape"].fillna(0.0) * k["available"]
    k["coach_fit"] = extra["coach_start"].fillna(k["p_start_shape"]).fillna(0.0) * k["available"]
    k["transfers_relative"] = extra["in_relative"].fillna(0.0) - extra["out_relative"].fillna(0.0)
    for c in (
        "role_depth", "role_wide", "talent20_cbit", "talent20_ex_bps",
        "shrunk_share_xg", "shrunk_share_xa", "tm_log_val",
    ):
        k[c] = extra[c]
    k["miss_start"] = k["p_start_shape"].fillna(0.0) * k["unavailable"]
    k["miss_xg"] = extra["share_xg"].fillna(0.0) * k["p_start_shape"].fillna(0.0) * k["unavailable"]
    k["miss_xa"] = extra["share_xa"].fillna(0.0) * k["p_start_shape"].fillna(0.0) * k["unavailable"]

    # Mask post-deadline additions to NaN (for ranks) and 0 (for sums) so they cannot perturb others.
    sum_cols = ("strong", "coach_fit", "miss_start", "miss_xg", "miss_xa")
    rank_cols = (
        "strong", "coach_fit", "m_price", "m_ownership", "p_pts_6", "transfers_relative",
        "talent20_cbit", "talent20_ex_bps", "role_depth", "role_wide", "shrunk_share_xg",
        "tm_log_val",
    )
    ks = k.copy()
    for c in sum_cols:
        ks.loc[~valid_pool, c] = 0.0
    kr = k.copy()
    for c in rank_cols:
        kr.loc[~valid_pool, c] = np.nan

    club_s = ks.groupby(TEAM_KEY, observed=True)
    role_s = ks.groupby([*TEAM_KEY, "position"], observed=True)
    club_r = kr.groupby(TEAM_KEY, observed=True)
    role_r = kr.groupby([*TEAM_KEY, "position"], observed=True)
    match_r = kr.groupby(MATCH_KEY, observed=True)
    gw_r = kr.groupby(["season", "gw"], observed=True)

    result = {}
    for c in ("strong", "coach_fit"):
        result[f"team_other_{c}"] = club_s[c].transform("sum") - ks[c]
        result[f"role_other_{c}"] = role_s[c].transform("sum") - ks[c]
        result[f"role_rank_{c}"] = role_r[c].rank(ascending=False)
    for c in ("m_price", "m_ownership", "p_pts_6", "transfers_relative"):
        result[f"week_rank_{c}"] = gw_r[c].rank(pct=True)
        result[f"role_rank_{c}"] = role_r[c].rank(pct=True)
    for c in ("talent20_cbit", "talent20_ex_bps", "role_depth", "role_wide"):
        result[f"role_rank_{c}"] = role_r[c].rank(pct=True)

    result["role_missing_starts"] = role_s["miss_start"].transform("sum") - ks["miss_start"]
    result["team_missing_xg_share"] = club_s["miss_xg"].transform("sum") - ks["miss_xg"]
    result["team_missing_xa_share"] = club_s["miss_xa"].transform("sum") - ks["miss_xa"]
    result["team_rank_ex_bps"] = club_r["talent20_ex_bps"].rank(pct=True)
    result["match_rank_ex_bps"] = match_r["talent20_ex_bps"].rank(pct=True)
    result["team_rank_xg_share"] = club_r["shrunk_share_xg"].rank(pct=True)
    result["role_rank_tm_val"] = role_r["tm_log_val"].rank(pct=True)
    result["team_rank_tm_val"] = club_r["tm_log_val"].rank(pct=True)

    # Opponent missing attacking firepower and missing starters (masked by valid_pool)
    opp_miss = (
        ks.groupby(TEAM_KEY, observed=True)[["miss_xg", "miss_start"]]
        .sum()
        .reset_index()
        .rename(columns={
            "team": "opponent",
            "miss_xg": "opp_missing_xg_share",
            "miss_start": "opp_missing_starts",
        })
    )
    opp_mapped = k[[*MATCH_KEY, "opponent"]].merge(
        opp_miss, on=[*MATCH_KEY, "opponent"], how="left", validate="many_to_one"
    )
    result["opp_missing_xg_share"] = pd.Series(opp_mapped["opp_missing_xg_share"].to_numpy(), index=rows.index)
    result["opp_missing_starts"] = pd.Series(opp_mapped["opp_missing_starts"].to_numpy(), index=rows.index)

    # Targeted physical matchup products (opp_cbit = CBIT forced by opponent; opp_tm_*_for = opp creates)
    result["opp_work"] = extra["opp_cbit"] * extra["talent20_cbit"]
    result["home_work"] = extra["club_cbit"] * extra["talent20_cbit"]
    result["match_set_threat"] = (
        extra["shrunk_share_set_xg"]
        * extra["club_tm_xg_set_for"].fillna(0.35)
        * extra["opp_tm_xg_set_ag"].fillna(0.35)
        / 0.12
    )
    result["match_save_env"] = extra["shrunk_saves"] * extra["opp_tm_sot_for"].fillna(4.3) / 4.3
    result["match_field_tilt_def"] = extra["shrunk_cbit"] * extra["opp_tm_touches_box_for"].fillna(24.0) / 24.0
    result["fc_in_pool"] = valid_pool.astype(float)
    return pd.DataFrame(result)


def make(data):
    """Build causal extra inputs aligned 1-to-1 with data (2020-21 to 2025-26)."""
    row_index = data.index
    data = data.reset_index(drop=True)
    seasons = sorted(data["season"].unique())
    if any(s not in SEASONS for s in seasons):
        raise ValueError(f"Unsupported or locked season requested: {seasons}")

    # Load pre-deadline fplcache news intelligence + real FPL deadlines first
    news_intel, real_deadlines = load_fplcache_news_intel(seasons)
    f, deadlines = fixture_table(seasons, real_deadlines=real_deadlines)
    fm_teams, fm_players = extract_fotmob(f)
    dc_odds = load_opening_dc_odds(f, deadlines)

    # Load raw player match stats for past history ONLY (strictly filtered to seasons)
    pcols = [
        *ROW_KEY, "code", "name", "position", "team", "opponent", "minutes", "fm_minutes",
        "fm_started", "fm_in_squad", "fm_xg", "fm_tackles", "fm_clearances",
        "fm_interceptions", "fm_blocks", "clean_sheets", "transfers_in",
        "transfers_out", "selected",
    ]
    raw_stat_cols = sorted(
        set(pcols + list(STATS.values())).difference({"cbit", "def_hit", "mid_hit", "open_xg", "set_xg", "header_xg", "pen_xg"})
    )
    p = pd.read_csv(model.PLAYERS, usecols=raw_stat_cols)
    p = p.loc[p["season"].isin(seasons)].copy()
    p = p.merge(f[[*MATCH_KEY, "ready"]], on=MATCH_KEY, validate="many_to_one")
    p[["team", "opponent"]] = p[["team", "opponent"]].replace(build.TEAM_NAMES)
    p = p.merge(fm_teams[[*TEAM_KEY, "coach", "backline", "tm_passes_for"]].rename(columns={"tm_passes_for": "team_passes"}),
                on=TEAM_KEY, how="left", validate="many_to_one")
    p = p.merge(fm_players, on=[*MATCH_KEY, "code"], how="left", validate="many_to_one")
    p["cbit"] = p[["fm_tackles", "fm_clearances", "fm_interceptions", "fm_blocks"]].sum(axis=1, min_count=1)
    p["def_hit"] = p["cbit"].ge(10).where(p["cbit"].notna()).astype(float)
    p["mid_hit"] = (p["cbit"] + p["fm_recoveries"]).ge(12).where(p["cbit"].notna()).astype(float)
    p["pen_xg"] = (p["fm_xg"] - p["fm_npxg"]).clip(lower=0.0)

    q = data[[
        *ROW_KEY, "gw", "team", "code", "position", "opponent", "t_mkt_goals", "o_mkt_goals",
        "t_ts_goals", "o_ts_goals", "news_chance", "m_price", "m_ownership",
    ]].join(deadlines, on=["season", "gw"])
    q = q.join(p.set_index(ROW_KEY)[["name"]], on=ROW_KEY)
    q = q.merge(f[[*MATCH_KEY, "kickoff"]], on=MATCH_KEY, how="left", validate="many_to_one")
    q = q.merge(dc_odds, on=TEAM_KEY, how="left", validate="many_to_one")
    q["mkt_has_odds"] = q["mkt_has_odds"].fillna(0.0)
    odds_allowed = pd.Series(False, index=q.index)
    valid_kt = q["kickoff"].notna() & q["deadline"].notna()
    if valid_kt.any():
        odds_allowed.loc[valid_kt] = [
            conservative_odds_time(k.to_pydatetime()) <= d.to_pydatetime()
            for k, d in zip(q.loc[valid_kt, "kickoff"], q.loc[valid_kt, "deadline"])
        ]
    t_mkt = q["t_mkt_goals"].where(odds_allowed)
    o_mkt = q["o_mkt_goals"].where(odds_allowed)
    q["best_attack"] = q["mkt_dc_attack"].combine_first(t_mkt).combine_first(q["t_ts_goals"]).fillna(1.45).clip(lower=0.25)
    q["best_against"] = q["mkt_dc_against"].combine_first(o_mkt).combine_first(q["o_ts_goals"]).fillna(1.45).clip(lower=0.25)

    if Path(NEWS_FILE).exists():
        news = pd.read_csv(NEWS_FILE, usecols=[*NEWS_KEY, *SNAPSHOT])
        news["fc_status"] = pd.Categorical(news["fc_status"], categories=STATUS)
        q = q.merge(news, on=NEWS_KEY, how="left", validate="one_to_one")
    else:
        q = q.assign(**dict.fromkeys(SNAPSHOT, np.nan))
        q["fc_status"] = pd.Categorical(q["fc_status"], categories=STATUS)
    q["fc_chance"] = q["fc_chance"].combine_first(q["news_chance"])

    # Merge parsed news text intelligence and compute exact UTC day difference directly
    q = q.merge(news_intel, on=["season", "gw", "code"], how="left", validate="many_to_one")
    q["fc_days_to_back"] = (
        (q["fc_expected_back_dt"] - q["kickoff"]).dt.total_seconds().div(86400.0).clip(lower=-30.0, upper=180.0)
    )
    in_snapshot = q["fc_in_snapshot"]
    fc_team = q["fc_team"]
    tm_feats = load_transfermarkt_features(q)
    q = q.drop(columns=["fc_expected_back_dt", "fc_in_snapshot", "fc_team", "fc_alt_name", "name"])

    # Attach pre-deadline fields to past rows ONLY for causal history computation
    p = p.join(q.set_index(ROW_KEY)[["best_attack", "fc_chance", "m_price", "m_ownership"]], on=ROW_KEY)
    if q["deadline"].isna().any():
        raise ValueError("No kickoff time for a gameweek")
    p = p.loc[p["ready"].notna()].copy()

    # Causal team coach & backline lookup (strictly ready < deadline)
    teams = fm_teams.merge(f[[*MATCH_KEY, "ready"]], on=MATCH_KEY).sort_values("ready", kind="stable")
    teams = teams.loc[teams["coach"].notna()].copy()
    teams["team_coach_n"] = teams.groupby(["team", "coach"]).cumcount() + 1
    teams["matches_with_backline"] = teams.groupby(["team", "backline"]).cumcount()
    q = q.join(
        lookup(q, teams, ["team"], ["coach", "backline", "team_coach_n", "matches_with_backline"]).drop(columns="ready")
    )
    q["coach"] = q["coach"].astype(float)
    p["coach"] = p["coach"].astype(float)

    direct_fields = [
        *SNAPSHOT,
        "fc_news_has_text", "fc_news_loan_out", "fc_news_suspended",
        "fc_news_illness_knock", "fc_news_muscle_joint", "fc_days_to_back",
        "fc_cost_change_start", "fc_cost_change_event", "fc_form",
        "mkt_dc_attack", "mkt_dc_against", "mkt_dc_cs", "mkt_dc_conc_pairs",
        "mkt_ah_team", "mkt_has_odds", "best_attack", "best_against",
        "backline", "team_coach_n", "matches_with_backline",
    ]
    parts = [
        q[direct_fields],
        tm_feats,
        minutes_history(q, p),
        talent_history(q, p),
        pass_history(q, p),
        matchup_history(q, p, fm_teams, f),
    ]
    activity = q[ROW_KEY].join(p.set_index(ROW_KEY)[["selected", "transfers_in", "transfers_out"]], on=ROW_KEY)
    denom = activity["selected"].clip(lower=10000)
    parts.append(pd.DataFrame({
        "in_relative": activity["transfers_in"] / denom,
        "out_relative": activity["transfers_out"] / denom,
        "net_relative": (activity["transfers_in"] - activity["transfers_out"]) / denom,
    }))
    extra = pd.concat(parts, axis=1)
    final = extra.join(context_inputs(data, extra, in_snapshot, fc_team))
    if not final.columns.is_unique:
        raise ValueError("Extra inputs have duplicate column names")
    final.index = row_index
    return final


def main():
    parser = argparse.ArgumentParser(description="Make the v4 extra inputs.")
    parser.add_argument("--final", action="store_true", help="include 2026-27 (the final test only)")
    final = parser.parse_args().final
    if final:
        use_final()
    # Load strictly 2020-21..2025-26 rows (never touches 2026-27), or with --final also 2026-27
    data = pd.read_csv(model.FEATURES, low_memory=False)
    data = data.loc[data["season"].isin(SEASONS)].copy()
    data = data.loc[~((data["season"] == model.TRAIN[0]) & (data["gw"] <= model.SKIP_GWS))].reset_index(drop=True)
    print(f"Building next_features for {len(data)} rows ({sorted(data['season'].unique())})...", flush=True)
    extra = make(data)
    out = pd.concat([data[["season", "gw", "fixture", "element"]].reset_index(drop=True), extra.reset_index(drop=True)], axis=1)
    if final:
        # 2026-27 must change nothing in the earlier rows (no leak back in time).
        normal = ROOT / "data" / "processed" / "next_features.pkl"
        old = out.loc[out["season"] != FINAL_SEASON].reset_index(drop=True)
        pd.testing.assert_frame_equal(old, pd.read_pickle(normal))
        print(f"The 2020-21..2025-26 rows are the same as in {normal}")
    out.to_pickle(OUT_PKL)
    print(f"Saved {OUT_PKL} ({len(out)} rows, {len(extra.columns)} extra features).")

    print("\nDixon-Coles opening market coverage by season:")
    print(out.groupby("season")["mkt_has_odds"].mean().round(3).to_string())
    print("\nTransfermarkt causal valuation coverage by season:")
    print(out.groupby("season")[["tm_log_val", "tm_val_chg_1y", "tm_age", "tm_height"]].agg(lambda s: s.notna().mean()).round(3).to_string())
    print("\nNews text intelligence coverage (non-zero share):")
    for col in ("fc_news_has_text", "fc_news_loan_out", "fc_news_suspended", "fc_news_illness_knock", "fc_news_muscle_joint"):
        print(f"  {col:24} {out[col].fillna(0).mean():.4f}")
    print(f"  {'fc_days_to_back (notna)':24} {out['fc_days_to_back'].notna().mean():.4f}")
    days_ok = out["fc_days_to_back"].dropna()
    if len(days_ok):
        print(f"  fc_days_to_back quantiles: p10={days_ok.quantile(0.1):.1f}, med={days_ok.median():.1f}, p90={days_ok.quantile(0.9):.1f}")

    # Sanity check directionality of opp_cbit vs club_cbit (higher opp_cbit vs strong possession teams!)
    chk = data[["season", "opponent"]].assign(opp_cbit=out["opp_cbit"].to_numpy(), opp_fm_xg=out["opp_fm_xg"].to_numpy())
    top_cbit = chk.groupby("opponent")["opp_cbit"].mean().sort_values(ascending=False).head(5)
    print("\nTop 5 opponents forcing highest opp_cbit (should be possession-heavy teams like Man City/Arsenal/Liverpool):")
    print(top_cbit.round(2).to_string())

    # Market calibration check using actual final match score (strictly 2020-21..2025-26)
    m = data[["season", "fixture", "team", "t_mkt_goals", "o_mkt_goals"]].copy()
    m["dc_att"] = out["mkt_dc_attack"].to_numpy()
    m["dc_cs"] = out["mkt_dc_cs"].to_numpy()
    pl = pd.read_csv(model.PLAYERS, usecols=["season", "fixture", "team", "was_home", "team_h_score", "team_a_score"])
    pl = pl.loc[pl["season"].isin(SEASONS)].drop_duplicates(["season", "fixture", "team"]).copy()
    pl["team"] = pl["team"].replace(build.TEAM_NAMES)
    pl["real_goals"] = np.where(pl["was_home"], pl["team_h_score"], pl["team_a_score"]).astype(float)
    pl["opp_goals"] = np.where(pl["was_home"], pl["team_a_score"], pl["team_h_score"]).astype(float)
    pl["real_cs"] = (pl["opp_goals"] == 0).astype(float)
    tm = m.drop_duplicates(["season", "fixture", "team"]).merge(
        pl[["season", "fixture", "team", "real_goals", "real_cs"]], on=["season", "fixture", "team"]
    )
    both = tm.dropna(subset=["t_mkt_goals", "dc_att"])
    old_rmse = float(np.sqrt(np.mean((both["real_goals"] - both["t_mkt_goals"]) ** 2)))
    new_rmse = float(np.sqrt(np.mean((both["real_goals"] - both["dc_att"]) ** 2)))
    old_cs_brier = float(np.mean((both["real_cs"] - np.exp(-both["o_mkt_goals"])) ** 2))
    new_cs_brier = float(np.mean((both["real_cs"] - both["dc_cs"]) ** 2))
    print(f"\nMarket check ({len(both)} team-matches with both, final match score):")
    print(f"  Team goals RMSE:   old 1X2+OU {old_rmse:.4f} vs new DC+AH {new_rmse:.4f}")
    print(f"  Clean sheet Brier: old exp(-o_mkt) {old_cs_brier:.4f} vs new DC+AH {new_cs_brier:.4f}")


if __name__ == "__main__":
    main()
