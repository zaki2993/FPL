"""Make the model inputs (the features) from the processed tables.

Usage:
  .venv/bin/python src/features.py

One output row for each row of players.csv: one FPL player in one fixture.
The target is "points": the FPL points of the match. The seasons before
2025/26 get the defensive contribution points added (from the FotMob stats),
so all seasons use the same rules.

The time rule: a feature uses only the matches that finished before the FPL
deadline of the gameweek. Thus in a double gameweek, match 2 does not use match 1.
The deadline is the real FPL deadline (deadline_time in the last fplcache copy of
the season; 2026/27: the FPL API). The deadline from the kickoffs is too late when
the first match was moved after the deadline (2024/25 GW15: 13:30, the real one 11:00).

The fixture list at the deadline (for the rest days, the days to the next match and
the double gameweeks): the last vaastav copy of fixtures.csv before the deadline
(data/raw/vaastav_history/, see fetch.py). A match that started before the deadline,
or a match of the gameweek itself, has its final time. Another match has the time in
the copy. A match with no time in the copy, or with a time in the copy before the
deadline (it was moved, and the new time is not in the copy yet), is not known.
Known limit: the cup matches use their final times.

The groups (column prefix):
  p_   the player: playing time, attack, defence, goalkeeper, form, history
  t_   the team of the player, o_ the opponent: xG averages, ratings,
       team strength, betting market
  m_   the match facts: home/away, price, rest days, cups, transfers, ownership

Warm-up: the ratings and the team strength start in 2014/15. The Premier
League 2014/15-2019/20 and the Championship come from the footP project
(leagues_raw.csv, second_divisions.csv, Understat xG). From 2020/21, the
Premier League matches come from the FotMob pages (FotMob xG).
The Elo settings were tuned in the footP project (elo_params.json, league 47).

Output:
  data/processed/features.csv
"""
import bisect
import gzip
import glob
import json
import lzma
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.optimize import minimize

from build import (CURRENT, FOOTP, OLD_ODDS, ODDS_NAMES, OUT, RAW, SEASONS, TEAM_NAMES,
                   csv_rows, fpl_data, fpl_folder, kickoff, read_csv, source, write_csv)

SECOND = source(os.path.join(FOOTP, "second_divisions.csv"))
WARMUP = ["2014-15", "2015-16", "2016-17", "2017-18", "2018-19", "2019-20"]
NEW_RULES = "2025-26"  # the first season with the defensive contribution points
DC_LIMIT = {"DEF": 10, "MID": 12, "FWD": 12}  # the actions for +2 points (DEF: no recoveries)

DEADLINE = timedelta(minutes=90)  # the deadline from the kickoffs: 90 minutes before the first one (a check only)
HISTORY = os.path.join(RAW, "vaastav_history")  # the old fixture lists (fetch.py)
FRESH = timedelta(days=2)  # a match postponed after the deadline is kept only from a copy this new
MATCH = timedelta(hours=2)  # a match is finished 2 hours after the kickoff

PLAYER_HALF_LIFE = 3  # matches. In the "shape" values, the weight halves every 3 matches
SHAPE_MATCHES = 30  # the older matches have a weight below 0.001
MIN_MINUTES = 90  # the "for each 90 minutes" values are empty below this
SHOT_SKILL_XG = 5  # the shot skill is empty below this xG, and 5 is added to the divisor

TEAM_HALF_LIFE = 6  # matches, for the team xG averages
NEW_TEAM_WEIGHT = 3  # a promoted team starts with the relegated teams' values, weight 3 matches

ELO_BASE = 1500
PYR_K, PYR_HFA, PYR_GAP = 15, 45, 175  # pyramid Elo: goals, "margin_ac", 175 points gap
XG_K, XG_HFA = 40, 45  # xG-Elo: FotMob xG (Understat xG in the warm-up)

TS_HALF_LIFE = 480  # days, for the team-strength model
TS_RIDGE = 5.0  # the pull of the team strengths to the average
TS_HORIZON = int(TS_HALF_LIFE * math.log2(100)) + 1  # days. Older matches (weight < 0.01) are not used

REST_CAP = 14  # days
COUNT_CAP = 38  # the match counts stop at 38, so that the later seasons do not get new values
LEAGUE_MATCHES = 380  # the league mean xG uses the last 380 matches (one season)
BUSY_DAYS = 14  # the matches in the last 14 days
CUP_DAYS = 4  # a cup match within 4 days before or after
SQUAD_SIZE = 15  # each FPL manager has 15 players
PRICE_GWS = 3  # the price change over the last 3 gameweeks

# The FPL injury news ("chance of playing next round") at the deadline. AIrsenal saves a
# copy of the FPL API each day at 09:09 UTC, for 2025/26 (from 12 Sep 2025) and 2026/27.
AIRSENAL = os.path.join("AIrsenal", "src", "airsenal", "data")
NEWS = {"2025-26": "player_attributes_history_2526.csv", "2026-27": "player_attributes_history_2627.csv"}
NEWS_DAYS = 3  # a copy that is older than 3 days at the deadline is not used

PLAYER = ["p_min_6", "p_min_shape", "p_start_6", "p_start_shape", "p_60_6", "p_60_shape",
          "p_squad_6", "p_min_last", "p_since_played", "p_squad_last",
          "p_npxg90_10", "p_npxg90_shape", "p_xa90_10", "p_xa90_shape", "p_pen_xg_38",
          "p_def90_10", "p_saves90_10", "p_prevented90_38", "p_pts_6", "p_pts_played_6",
          "p_rating_10", "p_matches", "p_club_matches", "p_min_played_10", "p_shot_skill_38"]
TEAM = ["t_xg_for", "t_xg_against", "o_xg_for", "o_xg_against", "t_sot_against",
        "p_xg_share", "p_xa_share", "t_matches", "t_goals", "o_goals", "t_cs_chance",
        "pyr_elo_diff", "xg_elo_diff", "t_ts_goals", "o_ts_goals", "t_promoted", "o_promoted",
        "t_mkt_goals", "o_mkt_goals", "t_mkt_win", "mkt_draw"]
MATCH_FACTS = ["m_home", "position", "m_price", "m_rest_days", "m_games_14d", "m_cup_before",
               "m_cup_after", "m_dgw", "m_net_transfers", "m_ownership", "m_price_change",
               "m_days_to_next", "o_rest_days"]
# "news_chance" is not a model input. The model step uses it after the prediction.
IDS = ["season", "gw", "fixture", "element", "code", "name", "team", "opponent",
       "kickoff_time", "minutes", "points", "news_chance"]


def num(text):
    """A number from a CSV cell. Empty or "NULL" gives None."""
    return None if text in ("", "NULL", None) else float(text)


def mean(values):
    return sum(values) / len(values) if values else None


def ratio(a, b, scale=1.0):
    return scale * a / b if b else None


def fd_team(name):
    """The FotMob team name of a football-data team name (a lower-league club keeps its name)."""
    name = ODDS_NAMES.get(name, name)
    return TEAM_NAMES.get(name, name)


def utc(text):
    """'2014-08-16 12:45' (the footP files) -> a UTC datetime."""
    return datetime.strptime(text, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)


# Part 1: the matches ---------------------------------------------------------

def page_team_stats(season, match_id):
    """The score, the xG and the shots on target of a FotMob page: {key: (home, away)}.

    None if there is no page (fetch.py downloads a page 3 days after the match).
    """
    path = os.path.join(RAW, "fotmob", "matches", season, f"{match_id}.json.gz")
    if not os.path.exists(path):
        return None
    with gzip.open(path) as f:
        props = json.load(f)["props"]["pageProps"]
    out = {"names": tuple(t["name"] for t in props["header"]["teams"]),
           "score": tuple(int(t["score"]) for t in props["header"]["teams"])}
    for group in props["content"]["stats"]["Periods"]["All"]["stats"]:
        for item in group["stats"]:
            if item.get("key") in ("expected_goals", "ShotsOnTarget") and item["stats"][0] is not None:
                out.setdefault(item["key"], tuple(float(v) for v in item["stats"]))
    return out


def league_matches():
    """The Premier League matches, 2014/15 to now, sorted by kickoff.

    A match: season, kickoff, home, away (FotMob names), hg, ag (goals),
    hxg, axg, hsot, asot (the shots on target, None if unknown), div 1.
    """
    out = []
    for r in csv_rows(OLD_ODDS):
        season = r["season"].replace("/", "-")
        if r["league"] != "PremierLeague" or season not in WARMUP:
            continue
        out.append({"season": season, "kickoff": utc(r["date_time"]), "home": fd_team(r["home_team_name"]),
                    "away": fd_team(r["away_team_name"]), "hg": int(r["home_score"]), "ag": int(r["away_score"]),
                    "hxg": num(r["home_xg"]), "axg": num(r["away_xg"]),
                    "hsot": num(r["home_shots_on_target"]), "asot": num(r["away_shots_on_target"]), "div": 1})
    for r in read_csv(os.path.join(OUT, "match_ids.csv")):
        if r["finished"] != "True":
            continue
        s = page_team_stats(r["season"], r["fotmob_match"])
        if s is None:
            print(f"Check: {r['season']} match {r['fotmob_match']}: no FotMob page. The match is not used.")
            continue
        home, away = TEAM_NAMES[r["home"]], TEAM_NAMES[r["away"]]
        if s["names"] != (home, away):
            raise ValueError(f"{r['season']} match {r['fotmob_match']}: page teams {s['names']}, "
                             f"FPL teams {(home, away)}")
        out.append({"season": r["season"], "kickoff": kickoff(r["kickoff"]), "home": home, "away": away,
                    "hg": s["score"][0], "ag": s["score"][1],
                    "hxg": s.get("expected_goals", (None, None))[0], "axg": s.get("expected_goals", (None, None))[1],
                    "hsot": s.get("ShotsOnTarget", (None, None))[0], "asot": s.get("ShotsOnTarget", (None, None))[1],
                    "div": 1})
    out.sort(key=lambda m: m["kickoff"])
    return out


def second_matches():
    """The Championship matches (for the pyramid Elo), sorted by kickoff."""
    out = [{"season": r["season"].replace("/", "-"), "kickoff": utc(r["date_time"]),
            "home": fd_team(r["home_team_name"]), "away": fd_team(r["away_team_name"]),
            "hg": int(r["home_score"]), "ag": int(r["away_score"]), "div": 2}
           for r in csv_rows(SECOND) if r["league"] == "Championship" and num(r["home_score"]) is not None]
    out.sort(key=lambda m: m["kickoff"])
    return out


def league_teams(fixtures):
    """{season: the set of Premier League teams}, from the warm-up matches and all FPL fixtures."""
    teams = defaultdict(set)
    for m in fixtures:
        teams[m["season"]].update((m["home"], m["away"]))
    return teams


# Part 2: the ratings --------------------------------------------------------

def expected_home(r_home, r_away, hfa):
    """The expected score of the home team (1 win, 0.5 draw, 0 loss)."""
    return 1 / (1 + 10 ** (-(r_home + hfa - r_away) / 400))


def margin_ac(goal_diff, edge_home):
    """The goal-margin factor, damped for big wins by strong teams (footP "margin_ac")."""
    n = abs(goal_diff)
    g = 1.0 if n <= 1 else 1.5 if n == 2 else (11 + n) / 8
    if goal_diff == 0:
        return g
    winner_edge = edge_home if goal_diff > 0 else -edge_home
    return g * 2.2 / (0.001 * winner_edge + 2.2)


def poisson(lam, top=25):
    p = [math.exp(-lam)]
    for i in range(1, top + 1):
        p.append(p[-1] * lam / i)
    return p


def poisson_hda(lam_home, lam_away):
    """P(home win), P(draw), P(away win) for independent Poisson goals."""
    ph, pa = poisson(lam_home), poisson(lam_away)
    win = sum(a * sum(pa[:i]) for i, a in enumerate(ph))
    draw = sum(a * b for a, b in zip(ph, pa))
    total = sum(ph) * sum(pa)
    return win / total, draw / total, 1 - (win + draw) / total


def xg_score(xg_home, xg_away):
    """The xG "result" of the home team: P(win) + 0.5 * P(draw)."""
    win, draw, _ = poisson_hda(max(xg_home, 0.0), max(xg_away, 0.0))
    return win + 0.5 * draw


class PyramidElo:
    """The goals Elo over the Premier League and the Championship together.

    A promoted club keeps the rating that it earned in the Championship. In the
    first season, the Championship clubs start 175 points lower. A club new to
    both divisions starts with the mean rating of the clubs that left them.
    """

    def __init__(self, divisions):
        self.divisions = divisions  # {season: {team: 1 or 2}}
        self.ratings, self.season = {}, None

    def start(self, season):
        if season == self.season:
            return
        if self.season and season < self.season:
            raise ValueError(f"pyramid Elo: the season {season} comes after {self.season}")
        now = self.divisions[season]
        if self.season is None:
            self.ratings = {t: ELO_BASE - (PYR_GAP if d == 2 else 0) for t, d in now.items()}
        else:
            prev = self.divisions[self.season]
            left = [t for t in prev if t not in now]
            inherit = mean([self.ratings[t] for t in left]) or ELO_BASE
            for t in now:
                if t not in prev:
                    self.ratings[t] = inherit
        self.season = season

    def add(self, m):
        self.start(m["season"])
        rh, ra = self.ratings[m["home"]], self.ratings[m["away"]]
        diff = m["hg"] - m["ag"]
        score = 1.0 if diff > 0 else 0.0 if diff < 0 else 0.5
        delta = PYR_K * margin_ac(diff, rh + PYR_HFA - ra) * (score - expected_home(rh, ra, PYR_HFA))
        self.ratings[m["home"]], self.ratings[m["away"]] = rh + delta, ra - delta


class League:
    """The Premier League state: the xG-Elo, the team xG averages and the match counts.

    At a season start, a team that is new to the league gets the mean values
    of the relegated teams. The xG averages are EWMA (half-life 6 matches).
    """

    STATS = ("xg_for", "xg_against", "sot_against")

    def __init__(self, teams):
        self.teams = teams  # {season: set of teams}
        self.season = None
        self.elo = {}
        self.form = {}  # {team: {stat: [weighted sum, weight]}}
        self.matches = {}  # {team: matches in the current Premier League spell}
        self.recent = []  # the (home xG, away xG) of the last 380 matches
        self.decay = 0.5 ** (1 / TEAM_HALF_LIFE)

    def start(self, season):
        if season == self.season:
            return
        now = self.teams[season]
        if self.season is None:
            self.elo = {t: ELO_BASE for t in now}
            self.form = {t: {} for t in now}
            self.matches = {t: 0 for t in now}
        else:
            prev = self.teams[self.season]
            down = [t for t in prev if t not in now]
            elo = mean([self.elo[t] for t in down]) or ELO_BASE
            form = {}
            for stat in self.STATS:
                values = [self.value(t, stat) for t in down]
                values = [v for v in values if v is not None]
                if values:
                    form[stat] = [mean(values) * NEW_TEAM_WEIGHT, NEW_TEAM_WEIGHT]
            for t in now - prev:
                self.elo[t] = elo
                self.form[t] = {k: list(v) for k, v in form.items()}
                self.matches[t] = 0
        self.season = season

    def value(self, team, stat):
        s = self.form[team].get(stat)
        return s[0] / s[1] if s else None

    def update_form(self, team, stat, x):
        if x is None:
            return
        s = self.form[team].setdefault(stat, [0.0, 0.0])
        s[0] = s[0] * self.decay + x
        s[1] = s[1] * self.decay + 1

    def add(self, m):
        self.start(m["season"])
        h, a = m["home"], m["away"]
        if m["hxg"] is not None:
            rh, ra = self.elo[h], self.elo[a]
            delta = XG_K * (xg_score(m["hxg"], m["axg"]) - expected_home(rh, ra, XG_HFA))
            self.elo[h], self.elo[a] = rh + delta, ra - delta
            self.recent = self.recent[-(LEAGUE_MATCHES - 1):] + [(m["hxg"], m["axg"])]
        for team, xg_for, xg_against, sot_against in ((h, m["hxg"], m["axg"], m["asot"]),
                                                      (a, m["axg"], m["hxg"], m["hsot"])):
            self.update_form(team, "xg_for", xg_for)
            self.update_form(team, "xg_against", xg_against)
            self.update_form(team, "sot_against", sot_against)
            self.matches[team] += 1


# Part 3: the team-strength model ----------------------------------------------

class TeamStrength:
    """A Poisson model of the goals (attack and defence for each team), fitted on the xG.

    Each fit uses the matches that finished before the deadline. The weight of a
    match halves every 480 days. A promoted team gets a separate term. This is
    the same model as in the footP project (train_v5.dc_expected_goals).
    """

    def __init__(self, matches, teams):
        names = sorted({t for s in teams.values() for t in s})
        self.index = {t: i for i, t in enumerate(names)}
        self.teams = teams
        self.n = len(names)
        rows = [m for m in matches if m["hxg"] is not None]
        self.finish = [m["kickoff"] + MATCH for m in rows]
        self.day = np.array([m["kickoff"].date().toordinal() for m in rows])
        self.hi = np.array([self.index[m["home"]] for m in rows])
        self.ai = np.array([self.index[m["away"]] for m in rows])
        self.ph = np.array([self.promoted(m["season"], m["home"]) for m in rows])
        self.pa = np.array([self.promoted(m["season"], m["away"]) for m in rows])
        self.gh = np.array([m["hxg"] for m in rows])
        self.ga = np.array([m["axg"] for m in rows])
        self.theta = np.zeros(4 + 2 * self.n)
        self.theta[0], self.theta[1] = math.log(1.3), 0.2

    def promoted(self, season, team):
        """1 if the team was not in the Premier League in the season before."""
        seasons = sorted(self.teams)
        i = seasons.index(season)
        return float(i > 0 and team not in self.teams[seasons[i - 1]])

    def linear(self, theta, hi, ai, ph, pa):
        mu, hadv, patt, pdef = theta[:4]
        att, dfn = theta[4:4 + self.n], theta[4 + self.n:]
        eh = mu + hadv + att[hi] - dfn[ai] + patt * ph - pdef * pa
        ea = mu + att[ai] - dfn[hi] + patt * pa - pdef * ph
        return eh, ea

    def objective(self, theta, sl, w):
        hi, ai, ph, pa = self.hi[sl], self.ai[sl], self.ph[sl], self.pa[sl]
        gh, ga, n = self.gh[sl], self.ga[sl], self.n
        eh, ea = self.linear(theta, hi, ai, ph, pa)
        eh, ea = np.clip(eh, -10, 5), np.clip(ea, -10, 5)
        lh, la = np.exp(eh), np.exp(ea)
        att, dfn = theta[4:4 + n], theta[4 + n:]
        loss = (np.sum(w * (lh - gh * eh)) + np.sum(w * (la - ga * ea))
                + 0.5 * TS_RIDGE * (np.sum(att ** 2) + np.sum(dfn ** 2)))
        rh, ra = w * (lh - gh), w * (la - ga)
        grad = np.concatenate([
            [rh.sum() + ra.sum(), rh.sum(), (rh * ph).sum() + (ra * pa).sum(),
             -(rh * pa).sum() - (ra * ph).sum()],
            np.bincount(hi, rh, n) + np.bincount(ai, ra, n) + TS_RIDGE * att,
            -np.bincount(ai, rh, n) - np.bincount(hi, ra, n) + TS_RIDGE * dfn])
        return loss, grad

    def fit(self, deadline):
        """Fit the model on the matches that finished before the deadline."""
        today = deadline.date().toordinal()
        end = bisect.bisect_right(self.finish, deadline)
        start = int(np.searchsorted(self.day, today - TS_HORIZON))
        sl = slice(start, end)
        w = 0.5 ** ((today - self.day[sl]) / TS_HALF_LIFE)
        self.theta = minimize(self.objective, self.theta, args=(sl, w), jac=True,
                              method="L-BFGS-B", options={"maxiter": 500}).x

    def goals(self, season, home, away):
        """(home goals, away goals) that the model expects."""
        eh, ea = self.linear(self.theta, self.index[home], self.index[away],
                             self.promoted(season, home), self.promoted(season, away))
        return math.exp(min(max(eh, -10), 5)), math.exp(min(max(ea, -10), 5))


# Part 4: the betting market --------------------------------------------------

def bisect_root(f, lo, hi, steps=60):
    """The root of f on [lo, hi], with f(lo) > 0 and f(hi) < 0."""
    for _ in range(steps):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def power_probs(odds):
    """Decimal odds -> chances that add to 1 (the power method removes the margin)."""
    if any(o is None or o <= 1 for o in odds):
        return None
    q = [1 / o for o in odds]
    k = bisect_root(lambda k: sum(x ** k for x in q) - 1, 0.2, 10.0)
    p = [x ** k for x in q]
    return [x / sum(p) for x in p]


def odds_time(start):
    """The time when football-data takes the opening odds of a match that starts at "start".

    football-data takes them on Friday afternoon for the weekend matches (Friday to
    Monday) and on Tuesday afternoon for the midweek matches (Tuesday to Thursday).
    We use 12:00 UTC on that day.
    """
    back = (start.weekday() - 1) % 7 if start.weekday() in (1, 2, 3) else (start.weekday() - 4) % 7
    return (start - timedelta(days=back)).replace(hour=12, minute=0, second=0)


def market(row):
    """The market chances and goals of a fixture: (P home, P draw, P away, home goals, away goals).

    The market average odds, else Bet365. None if the odds are not complete.
    """
    def probs(names):
        for source in ("avg", "b365"):
            p = power_probs([num(row[f"{source}_{n}"]) for n in names])
            if p:
                return p
        return None

    hda, over = probs(("home", "draw", "away")), probs(("over25", "under25"))
    if not hda or not over:
        return None
    # The total goals from P(over 2.5), then the split from P(home) - P(away). Both Poisson.
    total = bisect_root(lambda t: over[0] - (1 - math.exp(-t) * (1 + t + t * t / 2)), 0.05, 12.0)

    def gap(s):
        h, _, a = poisson_hda((total + s) / 2, (total - s) / 2)
        return hda[0] - hda[2] - (h - a)
    s = bisect_root(gap, -total + 1e-6, total - 1e-6)
    return hda[0], hda[1], hda[2], (total + s) / 2, (total - s) / 2


# Part 5: the schedule (rest days and cups) -----------------------------------

def cup_schedule(fixtures):
    """{team: [(kickoff, known time)]} of the cup matches of the Premier League teams.

    A cup match is known after the team's match before it in the same competition
    (the result that sent the team to this round). A qualifier and its main
    competition count as one competition. The first match is always known.
    """
    teams = {t for f in fixtures for t in (f["home"], f["away"])}
    cups = defaultdict(list)
    for r in read_csv(os.path.join(OUT, "cups.csv")):
        for team in (r["home"], r["away"]):
            if team in teams:
                cups[(team, r["competition"].replace(" Qualification", ""))].append(kickoff(r["kickoff"]))
    events = defaultdict(list)
    for (team, _), times in cups.items():
        times.sort()
        known = datetime.min.replace(tzinfo=timezone.utc)
        for t in times:
            events[team].append((t, known))
            known = t + MATCH
    return events


def fixture_copies(season, final):
    """[(commit time, {fixture: (gw or None, kickoff or None)})] of the old vaastav lists, oldest first.

    final: {fixture: (FPL home team ID, away team ID)} of the final list. Each copy must have the same
    fixtures with the same teams (the FPL fixture ID does not change when a match moves).
    """
    out = []
    for path in sorted(glob.glob(os.path.join(HISTORY, season, "*.csv"))):
        name = os.path.basename(path)
        taken = datetime.strptime(name[:15], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
        copy, teams = {}, {}
        for r in csv_rows(path):
            copy[r["id"]] = (int(float(r["event"])) if r["event"] else None,
                             kickoff(r["kickoff_time"]) if r["kickoff_time"] else None)
            teams[r["id"]] = (r["team_h"], r["team_a"])
        if teams != final:
            raise ValueError(f"{season} {name}: the fixtures or teams are not the same as in the final list")
        out.append((taken, copy))
    if not out:
        raise FileNotFoundError(f"no old fixture lists for {season}: run fetch.py --history")
    return out


def league_known(final, copies, teams, gw, deadline):
    """{fixture: (gw, kickoff)}: the league matches as known at the deadline of gw.

    final: {fixture: (gw, kickoff or None)} of the final list. copies: fixture_copies() of the season.
    teams: {fixture: (home, away)}. The rules:
      1. A match that started before the deadline: its final time.
      2. A match of gw in the final list: its final time. The matches of gw are fixed at the
         deadline. Known limit: a kickoff time can still change after the deadline (2023/24 GW1
         Arsenal-Forest: 30 minutes). The copy is not used here: an old copy (2025/26 has gaps of
         up to 91 days) misses the TV changes, and that error is larger.
      3. Another match with a time after the deadline in the copy: the time in the copy. This
         also keeps a match of gw that was postponed after the deadline (it is in gw in the copy),
         but only if the copy is FRESH or newer: an older copy can miss a postponement that was
         announced before the deadline (2020/21 GW19 Leeds-Southampton: the copy is 10 days old).
      4. Else (no time in the copy, or a time before the deadline: it moved, and the new time is
         not in the copy): not known.
    A match from the copy (3) is not used if a team of it has a match from the final list (1 or 2)
    less than 1 day before or after it: the copy is older than the change (for example 2020/21
    GW18: Spurs-Fulham took the date of Spurs-Villa).
    """
    before = [(taken, copy) for taken, copy in copies if taken < deadline]
    if not before:
        raise ValueError(f"GW{gw}: no old fixture list before the deadline {deadline}")
    taken, copy = before[-1]
    sure, maybe = {}, {}
    for f, (final_gw, final_kickoff) in final.items():
        copy_gw, copy_kickoff = copy[f]
        in_copy = copy_kickoff is not None and copy_kickoff > deadline
        if final_kickoff is not None and (final_kickoff <= deadline or final_gw == gw):
            sure[f] = (final_gw, final_kickoff)
        elif in_copy and (copy_gw != gw or deadline - taken <= FRESH):
            maybe[f] = (copy_gw, copy_kickoff)
    times = defaultdict(list)
    for f, (_, t) in sure.items():
        for team in teams[f]:
            times[team].append(t)
    day = timedelta(days=1)
    out = dict(sure)
    for f, (g, t) in maybe.items():
        if not any(abs(t - other) < day for team in teams[f] for other in times[team]):
            out[f] = (g, t)
    return out


def schedule_facts(events, start):
    """The rest days, the matches in the last 14 days, the cups and the days to the next match.

    events: sorted [(kickoff, is a cup match)] of the team, as known at the deadline.
    """
    ev = events
    before = [(t, cup) for t, cup in ev if t < start]
    after = [(t, cup) for t, cup in ev if t > start]
    day = timedelta(days=1)
    return {"rest": min((start - before[-1][0]) / day, REST_CAP) if before else REST_CAP,
            "busy": sum(1 for t, _ in before if t >= start - BUSY_DAYS * day),
            "cup_before": int(any(cup and t >= start - CUP_DAYS * day for t, cup in before)),
            "cup_after": int(any(cup and t <= start + CUP_DAYS * day for t, cup in after)),
            "next": min((after[0][0] - start) / day, REST_CAP) if after else REST_CAP}


# Part 6: the players ---------------------------------------------------------

def fm(row, col):
    return float(row[col] or 0)


def adjusted_points(row):
    """The FPL points. Before 2025/26, add the defensive contribution points (FotMob stats)."""
    points = int(row["total_points"])
    limit = DC_LIMIT.get(row["position"])
    if row["season"] < NEW_RULES and limit and defence(row, row["position"]) >= limit:
        points += 2
    return points


def defence(row, position):
    """The defensive actions: tackles, clearances, blocks, interceptions (+ recoveries for MID/FWD)."""
    cbit = fm(row, "fm_tackles") + fm(row, "fm_clearances") + fm(row, "fm_blocks") + fm(row, "fm_interceptions")
    return cbit if position == "DEF" else cbit + fm(row, "fm_recoveries")


def past_match(row, team_sums):
    """The values of one past match of a player, for the player features."""
    xg_team, xa_team = team_sums[(row["season"], row["fixture"], row["team"])]
    return {"minutes": int(row["minutes"]), "fm_minutes": fm(row, "fm_minutes"),
            "start": float(row["fm_started"] == "True"), "squad": float(row["fm_in_squad"] == "True"),
            "sixty": float(int(row["minutes"]) >= 60),
            "npxg": fm(row, "fm_npxg"), "xg": fm(row, "fm_xg"), "xgot": fm(row, "fm_xgot"),
            "xa": fm(row, "fm_xa"), "def_DEF": defence(row, "DEF"), "def_MID": defence(row, "MID"),
            "saves": fm(row, "fm_saves"), "prevented": fm(row, "fm_xgot_faced") - fm(row, "fm_goals_conceded"),
            "points": row["points"], "rating": num(row["fm_rating"]), "team": row["team"],
            "team_xg": xg_team, "team_xa": xa_team}


def shape(matches, key):
    """The weighted average of the last matches. The weight halves every 3 matches."""
    recent = matches[-SHAPE_MATCHES:]
    weights = [0.5 ** ((len(recent) - 1 - i) / PLAYER_HALF_LIFE) for i in range(len(recent))]
    return sum(w * m[key] for w, m in zip(weights, recent)) / sum(weights)


def per90(matches, key, weighted=False):
    """90 x the stat / the FotMob minutes. Empty below 90 minutes."""
    weights = [0.5 ** ((len(matches) - 1 - i) / PLAYER_HALF_LIFE) if weighted else 1.0
               for i in range(len(matches))]
    minutes = sum(w * m["fm_minutes"] for w, m in zip(weights, matches))
    if sum(m["fm_minutes"] for m in matches) < MIN_MINUTES:
        return None
    return ratio(sum(w * m[key] for w, m in zip(weights, matches)), minutes, 90)


def player_features(history, row):
    """The player features from the past matches (history: all past matches, oldest first)."""
    out = {c: None for c in PLAYER + ["p_xg_share", "p_xa_share"]}
    out["p_matches"] = min(len(history), COUNT_CAP)
    out["p_club_matches"] = min(sum(1 for m in history if m["team"] == row["team"]), COUNT_CAP)
    if not history:
        return out
    played = [m for m in history if m["minutes"] > 0]
    last6, played10 = history[-6:], played[-10:]
    out.update({
        "p_min_6": mean([m["minutes"] for m in last6]), "p_min_shape": shape(history, "minutes"),
        "p_start_6": mean([m["start"] for m in last6]), "p_start_shape": shape(history, "start"),
        "p_60_6": mean([m["sixty"] for m in last6]), "p_60_shape": shape(history, "sixty"),
        "p_squad_6": mean([m["squad"] for m in last6]), "p_min_last": history[-1]["minutes"],
        "p_squad_last": history[-1]["squad"],
        "p_since_played": min(next(i for i, m in enumerate(reversed(history)) if m["minutes"] > 0),
                              COUNT_CAP) if played else None,
        "p_pen_xg_38": sum(m["xg"] - m["npxg"] for m in history[-38:]),
        "p_pts_6": mean([m["points"] for m in last6]),
        "p_pts_played_6": mean([m["points"] for m in played[-6:]]),
        "p_rating_10": mean([m["rating"] for m in played10 if m["rating"] is not None]),
        "p_min_played_10": sum(m["minutes"] for m in played10),
    })
    if played10:
        out["p_npxg90_10"] = per90(played10, "npxg")
        out["p_npxg90_shape"] = per90(played10, "npxg", weighted=True)
        out["p_xa90_10"] = per90(played10, "xa")
        out["p_xa90_shape"] = per90(played10, "xa", weighted=True)
        if row["position"] == "GK":
            out["p_saves90_10"] = per90(played10, "saves")
            out["p_prevented90_38"] = per90(played[-38:], "prevented")
        else:
            out["p_def90_10"] = per90(played10, "def_DEF" if row["position"] == "DEF" else "def_MID")
        xg = sum(m["xg"] for m in played[-38:])
        if xg >= SHOT_SKILL_XG:
            out["p_shot_skill_38"] = (sum(m["xgot"] for m in played[-38:]) - xg) / (xg + SHOT_SKILL_XG)
        club = [m for m in played if m["team"] == row["team"]][-10:]
        if sum(m["fm_minutes"] for m in club) >= MIN_MINUTES:
            out["p_xg_share"] = ratio(sum(m["xg"] for m in club), sum(m["team_xg"] for m in club))
            out["p_xa_share"] = ratio(sum(m["xa"] for m in club), sum(m["team_xa"] for m in club))
    return out


# Part 7: the injury news -----------------------------------------------------

def news_copies():
    """{(season, code): sorted [(time, chance of playing)]} from the daily FPL API copies.

    An empty chance means that FPL has no news for the player (100%).
    """
    out = defaultdict(list)
    for season, name in NEWS.items():
        for r in csv_rows(source(os.path.join(AIRSENAL, name))):
            time = datetime.fromisoformat(r["timestamp"])
            time = time.replace(tzinfo=timezone.utc) if time.tzinfo is None else time.astimezone(timezone.utc)
            chance = num(r["chance_of_playing_next_round"])
            out[(season, r["opta_code"].removeprefix("p"))].append((time, 100.0 if chance is None else chance))
    for copies in out.values():
        copies.sort()
    return out


def news_chance(copies, season, code, deadline):
    """The chance of playing in the last copy before the deadline. None if there is no recent copy."""
    player = copies.get((season, code), [])
    i = bisect.bisect_left(player, (deadline,))  # the copies before the deadline
    if not i or deadline - player[i - 1][0] > timedelta(days=NEWS_DAYS):
        return None
    return player[i - 1][1]


# Part 8: the main loop -------------------------------------------------------

def deadlines(fixtures):
    """{(season, gw): the real FPL deadline}, from the fplcache copy of the gameweek (else the last copy of the
    season; 2026/27: the FPL API)."""
    out = {}
    for season in sorted({f["season"] for f in fixtures}):
        if season == CURRENT:
            with open(os.path.join(fpl_folder(), "bootstrap-static.json"), encoding="utf-8") as f:
                events = json.load(f)["events"]
        else:
            files = sorted(glob.glob(os.path.join(RAW, "fplcache", season, "GW*.json.xz")))
            if not files:
                raise FileNotFoundError(f"no fplcache copies for {season}: run fetch.py --fplcache")
            with lzma.open(files[-1]) as f:
                events = json.load(f)["events"]
            # The copy of a gameweek (taken just before its deadline) has the deadline of that time.
            # A later copy can show a changed one (2021/22 GW18: 13:30 at the time, 16:00 later).
            for path in files:
                gw = int(os.path.basename(path)[2:4])
                with lzma.open(path) as f:
                    now = [e for e in json.load(f)["events"] if e["id"] == gw]
                out[(season, str(gw))] = kickoff(now[0]["deadline_time"])
        for e in events:
            out.setdefault((season, str(e["id"])), kickoff(e["deadline_time"]))

    # Check: the deadline from the kickoffs (the first kickoff - 90 minutes) against the real one.
    first = {}
    for f in fixtures:
        key = (f["season"], f["gw"])
        first[key] = min(first.get(key, f["kickoff"]), f["kickoff"])
    missing = sorted(key for key in first if key not in out)
    if missing:
        raise ValueError(f"no FPL deadline for {missing}")
    moved = sorted(key for key, t in first.items() if abs(t - DEADLINE - out[key]) > timedelta(minutes=1))
    print(f"Gameweeks where the real deadline is not the first kickoff - 90 minutes: {len(moved)}")
    for key in moved:
        print(f"  {key[0]} GW{key[1]}: real {out[key]:%Y-%m-%d %H:%M}, from the kickoffs {first[key] - DEADLINE:%Y-%m-%d %H:%M}")
    return {key: out[key] for key in first}


def team_features(league, strength, odds, season, fixture, team, opponent, home, start, deadline):
    """The team and opponent features of one fixture, at the deadline."""
    out = {"t_xg_for": league.value(team, "xg_for"), "t_xg_against": league.value(team, "xg_against"),
           "o_xg_for": league.value(opponent, "xg_for"), "o_xg_against": league.value(opponent, "xg_against"),
           "t_sot_against": league.value(team, "sot_against"), "t_matches": min(league.matches[team], COUNT_CAP),
           "xg_elo_diff": league.elo[team] - league.elo[opponent],
           "t_promoted": strength.promoted(season, team), "o_promoted": strength.promoted(season, opponent)}

    # The goals for this match: attack x defence / the league mean, with the home or away factor.
    home_xg = mean([h for h, _ in league.recent])
    away_xg = mean([a for _, a in league.recent])
    mean_xg = (home_xg + away_xg) / 2
    venue, other = (home_xg, away_xg) if home else (away_xg, home_xg)
    if None not in (out["t_xg_for"], out["o_xg_against"], out["o_xg_for"], out["t_xg_against"]):
        out["t_goals"] = out["t_xg_for"] * out["o_xg_against"] / mean_xg ** 2 * venue
        out["o_goals"] = out["o_xg_for"] * out["t_xg_against"] / mean_xg ** 2 * other
        out["t_cs_chance"] = math.exp(-out["o_goals"])
    else:
        out["t_goals"] = out["o_goals"] = out["t_cs_chance"] = None

    h, a = (team, opponent) if home else (opponent, team)
    goals = strength.goals(season, h, a)
    out["t_ts_goals"], out["o_ts_goals"] = goals if home else goals[::-1]

    # The odds are not used if football-data took them after the deadline (for example,
    # the midweek match of a double gameweek with a weekend deadline).
    mk = odds.get((season, fixture)) if odds_time(start) <= deadline else None
    if mk:
        p_home, p_draw, p_away, g_home, g_away = mk
        out.update({"t_mkt_goals": g_home if home else g_away, "o_mkt_goals": g_away if home else g_home,
                    "t_mkt_win": p_home if home else p_away, "mkt_draw": p_draw})
    else:
        out.update({"t_mkt_goals": None, "o_mkt_goals": None, "t_mkt_win": None, "mkt_draw": None})
    return out


def main():
    players = read_csv(os.path.join(OUT, "players.csv"))
    for r in players:
        r["team"], r["opponent"] = TEAM_NAMES[r["team"]], TEAM_NAMES[r["opponent"]]
        r["start"] = kickoff(r["kickoff_time"])
        r["points"] = adjusted_points(r)
    all_fixtures = [{"season": r["season"], "fixture": r["fpl_fixture"], "gw": r["gw"],
                     "home": TEAM_NAMES[r["home"]], "away": TEAM_NAMES[r["away"]],
                     "kickoff": kickoff(r["kickoff"]) if r["kickoff"] else None}
                    for r in read_csv(os.path.join(OUT, "match_ids.csv"))]
    fixtures = [f for f in all_fixtures if f["kickoff"]]
    odds = {(r["season"], r["fpl_fixture"]): market(r) for r in read_csv(os.path.join(OUT, "odds.csv"))}
    # The kickoff of each fixture from match_ids.csv. A few kickoffs in players.csv are different.
    starts = {(f["season"], f["fixture"]): f["kickoff"] for f in fixtures}

    # The team sums of the FPL players in each match (for the player share of the team xG and xA).
    team_sums = defaultdict(lambda: [0.0, 0.0])
    for r in players:
        s = team_sums[(r["season"], r["fixture"], r["team"])]
        s[0] += fm(r, "fm_xg")
        s[1] += fm(r, "fm_xa")

    # The FPL managers in each gameweek: the sum of the owners / 15 (one count for each player).
    owners = defaultdict(dict)
    prices = defaultdict(dict)  # {(season, code): {gw: price}}
    for r in players:
        owners[(r["season"], r["gw"])].setdefault(r["element"], int(r["selected"]))
        prices[(r["season"], r["code"])].setdefault(int(r["gw"]), int(r["value"]) / 10)
    # A gameweek with blank teams has fewer rows, so use the highest value so far in the season.
    managers, high = {}, {}
    for season, gw in sorted(owners, key=lambda k: (k[0], int(k[1]))):
        high[season] = max(sum(owners[(season, gw)].values()) / SQUAD_SIZE, high.get(season, 0))
        managers[(season, gw)] = high[season]

    # The final fixture list of each season, and the old lists (for the fixtures known at each deadline).
    final, teams_of, copies_of = defaultdict(dict), defaultdict(dict), {}
    for f in all_fixtures:
        final[f["season"]][f["fixture"]] = (int(f["gw"]) if f["gw"] else None, f["kickoff"])
        teams_of[f["season"]][f["fixture"]] = (f["home"], f["away"])
    for season in final:
        _, fpl_fixtures = fpl_data(season)
        ids = {str(fx["id"]): (str(fx["team_h"]), str(fx["team_a"])) for fx in fpl_fixtures}
        if ids.keys() != final[season].keys():
            raise ValueError(f"{season}: match_ids.csv and the FPL fixtures do not have the same fixtures")
        copies_of[season] = fixture_copies(season, ids)

    matches, championship = league_matches(), second_matches()
    teams = league_teams(matches + fixtures)
    divisions = defaultdict(dict)
    for m in championship + matches:
        divisions[m["season"]][m["home"]] = divisions[m["season"]][m["away"]] = m["div"]
    for s in SEASONS:
        for t in teams[s]:
            divisions[s][t] = 1
    league, pyramid, strength = League(teams), PyramidElo(divisions), TeamStrength(matches, teams)
    cup_events = cup_schedule(fixtures)
    times = deadlines(fixtures)
    copies = news_copies()

    # The things to add to the state, in time order: the league matches, the Championship
    # matches (pyramid Elo only) and the player rows.
    queue = sorted([(m["kickoff"] + MATCH, 0, i) for i, m in enumerate(matches)]
                   + [(m["kickoff"] + MATCH, 1, i) for i, m in enumerate(championship)]
                   + [(r["start"] + MATCH, 2, i) for i, r in enumerate(players)])
    history = defaultdict(list)  # {code: the past matches of the player, oldest first}
    by_gw = defaultdict(list)
    for r in players:
        by_gw[(r["season"], r["gw"])].append(r)

    fields = PLAYER + TEAM + MATCH_FACTS
    columns = IDS + fields
    out = []
    empty = defaultdict(Counter)
    season_rows = Counter()
    news_rows = defaultdict(Counter)
    first_news_gw = {}
    q = no_fotmob = 0
    postponed = defaultdict(list)  # the gameweeks of the matches that were moved after the deadline
    for key in sorted(by_gw, key=lambda k: times[k]):
        deadline = times[key]
        season = key[0]
        while q < len(queue) and queue[q][0] <= deadline:
            _, kind, i = queue[q]
            if kind == 0:
                league.add(matches[i])
                pyramid.add(matches[i])
            elif kind == 1:
                pyramid.add(championship[i])
            elif players[i]["fm_minutes"] == "":
                no_fotmob += 1  # no FotMob data (no page yet): the match is not used
            else:
                history[players[i]["code"]].append(past_match(players[i], team_sums))
            q += 1
        league.start(season)
        pyramid.start(season)
        strength.fit(deadline)

        # The league matches as known at the deadline, and the events of each team for the rest days.
        known = league_known(final[season], copies_of[season], teams_of[season], int(key[1]), deadline)
        events, this_gw = defaultdict(list), defaultdict(list)
        for f, (g, t) in known.items():
            if g == int(key[1]) and final[season][f][0] != g:
                postponed[season].append(g)
            for team in teams_of[season][f]:
                events[team].append((t, False))
                if g == int(key[1]):
                    this_gw[team].append((t, f))
        for team, cups in cup_events.items():
            events[team] += [(t, True) for t, known_at in cups if known_at <= deadline]
        for team in events:
            events[team].sort()
        cache = {}
        for r in by_gw[key]:
            if r["start"] < deadline:
                raise ValueError(f"{season} fixture {r['fixture']}: the kickoff is before the deadline")
            home = r["was_home"] == "True"
            ck = (r["fixture"], r["team"])
            if ck not in cache:
                start = starts[(season, r["fixture"])]
                facts = schedule_facts(events[r["team"]], start)
                order = sorted(this_gw[r["team"]])
                cache[ck] = {**team_features(league, strength, odds, season, r["fixture"],
                                             r["team"], r["opponent"], home, start, deadline),
                             "pyr_elo_diff": pyramid.ratings[r["team"]] - pyramid.ratings[r["opponent"]],
                             "m_rest_days": facts["rest"], "m_games_14d": facts["busy"],
                             "m_cup_before": facts["cup_before"], "m_cup_after": facts["cup_after"],
                             "m_days_to_next": facts["next"],
                             "o_rest_days": schedule_facts(events[r["opponent"]], start)["rest"],
                             "m_dgw": 0 if len(order) == 1 else 1 + [f for _, f in order].index(r["fixture"])}
            row = {c: r[c] for c in IDS if c != "news_chance"}
            row["news_chance"] = news_chance(copies, season, r["code"], deadline)
            row.update(cache[ck])
            row.update(player_features(history[r["code"]], r))

            gw = int(r["gw"])
            price = prices[(season, r["code"])]
            old = [g for g in price if g <= gw - PRICE_GWS]
            n = managers[key]
            row.update({"m_home": int(home), "position": r["position"], "m_price": int(r["value"]) / 10,
                        "m_net_transfers": (int(r["transfers_in"]) - int(r["transfers_out"])) / n,
                        "m_ownership": int(r["selected"]) / n,
                        "m_price_change": price[gw] - price[max(old)] if old else None})
            season_rows[season] += 1
            chance = row["news_chance"]
            if chance is not None:
                news_rows[season]["all"] += 1
                news_rows[season]["flagged"] += chance < 100
                first_news_gw[season] = min(gw, first_news_gw.get(season, gw))
            for col in fields:
                value = row[col]
                if value is None:
                    empty[season][col] += 1
                    row[col] = ""
                elif isinstance(value, float):
                    row[col] = round(value, 4)
            order = (season, row["kickoff_time"], int(row["fixture"]), int(row["element"]))
            out.append((order, tuple(row[c] for c in columns)))

    # Check: the empty cells of each feature, for each season.
    print(f"Rows: {len(out)} (players.csv: {len(players)}). Past player rows with no FotMob data: {no_fotmob}")
    for col in fields:
        counts = {s: empty[s][col] for s in SEASONS}
        if any(counts.values()):
            print(f"  {col:18} empty: {counts}")
    print("Matches of a gameweek at the deadline that were moved after it (no rows), by gameweek:",
          {s: dict(Counter(g)) for s, g in postponed.items()})
    for season in NEWS:
        counts = news_rows[season]
        print(f"Injury news {season}: {counts['all']} of {season_rows[season]} rows, "
              f"from GW{first_news_gw.get(season, '-')}, {counts['flagged']} rows with a chance below 100%")

    out.sort(key=lambda item: item[0])
    write_csv(os.path.join(OUT, "features.csv"), (dict(zip(columns, values)) for _, values in out), columns)
    print(f"Saved {len(out)} rows, {len(fields)} features.")


if __name__ == "__main__":
    main()
