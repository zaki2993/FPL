"""Test the timing of the chips (Bench Boost, Triple Captain, Free Hit), and the chip rule to use.

Usage:
  .venv/bin/python src/chip_test.py

Result (2026-11-18): the "new" rule is kept. It added +6, +8, +9 points (2022/23-2024/25) and +34
(2025/26) over the "old" rule. It is only a little better than random weeks, and far below the
hindsight ceiling (about 100 points a season). Output: models/eval/chip_test/.

The design ("same state"): for each test season, one common path is played with no chips
(the master model and optimize.py). At each gameweek t of that path, from the same state
(squad, bank, free transfers), the script also solves the week with each chip and records the
REAL gain of the chip in that week: the official FPL points with the chip minus the points
without it (both after the hits). A timing rule is a set of (week, chip). Its score is the sum
of the gains of the weeks that it picks. All rules use the same gains, so the comparison is paired.

Known limits (the same for all rules):
  - A Bench Boost or Triple Captain week can make other transfers than the path. The effect on
    the later weeks is not counted. A Free Hit returns to the old squad, so it has no later effect.
  - The free transfers after a chip are not counted.
  - The Wildcard is not in this test (its effect is not in one week). The Assistant Manager chip
    (2024/25) is not used.
  - There is no saved copy of the fixture list at each deadline. The script uses the original
    rounds (FotMob) and the final weeks (see known_matches). A match that was moved EARLIER is
    known only in its new week; a blank week from a move is known only in that week. Thus the
    rules know less than real managers, not more. One small leak stays: a match that was stopped
    after the deadline (Bournemouth-Luton 2023/24 GW17) shows as a blank in that week. The model
    predictions (features.py) use the final fixtures.

The predictions: the master blend (models/eval/base_<season>_s0-1-2.npz, seed group 0, trained
only on the seasons before), x the FPL chance of playing at the deadline. The points: total_points
of players.csv (official FPL points).

The players at the deadline: the fplcache copy of the gameweek (the same copy as
fplcache_features.csv): the club, the position, the price (now_cost), the status and the chance
of playing. A player can be bought if he is in the copy, his status is not "u" or "n" and his
chance is not 0. A squad player who is not in the copy has left the league: he scores 0 and can
be sold. The prediction for one match of a player: his last model prediction before the news,
x his chance in the copy.

The season rules:
  free transfers +1 each week, max 2 (2022/23, 2023/24) or 5 (2024/25, 2025/26). 2022/23 GW17
  unlimited (the World Cup); after it, the free transfers of before GW17 + 1. 2025/26 GW16: up to
  5 (AFCON). 2022/23 GW7 has no match: no decision, +1 free transfer. A hit costs 4 points. The
  plan has 3 weeks (weights 1, 0.85, 0.72).
  Chips: 2022/23-2024/25: 1 Bench Boost, 1 Triple Captain, 1 Free Hit for GW1-38.
         2025/26: one set for GW1-19 and one set for GW20-38 (the first set is lost after GW19).
  One chip in a week. No chip in GW1 in this test (the path has no squad before GW1). No Free Hit
  in 2 weeks in a row (also GW19 and GW20 of 2025/26). No chip in a week with no match.
  The captain (and the automatic substitutions) use the minutes: a player with 0 minutes did
  not play. Triple Captain: the captain x3 (the vice-captain if the captain did not play).
  Bench Boost: all 15 score, no substitutions.

What is known at the deadline of week t (no look ahead):
  the predictions of the rows of week t (one match), the fixtures of week t, and for a later week
  w: the original rounds, plus the moved matches whose original round is t or before and whose
  new week is before t + 1 (HORIZON = 1: a moved match is known only in its own week, because
  some new dates were announced less than 1 week before, for example 2022/23 GW20). Thus a double
  or blank week is never known early. The plan of optimize.py uses the same rule.
  The rules see all the weeks of the window (also a week that later had no match, as 2022/23 GW7).

The chip estimates at the deadline of week t, for week w (the current squad, the prediction for
one match x the matches of the club in week w):
  bench_boost     the sum of the 15 squad players
  triple_captain  the best squad player
  free_hit        the best 11 of all players minus the best 11 of the squad (by the estimates;
                  no formation rule)
  normal          the same value if each club has 1 match in week w.

The rules (all fixed before the run):
  old    the rule of the earlier backtest: a chip is used in week t if its estimate now is strictly
         higher than in each later week of its window. If the chips left are as many as the weeks
         left, one chip is used (order: bench_boost, triple_captain, free_hit).
  new    forced first: if the chips left are as many as the weeks left, one chip is used (the
         highest estimate / normal value). Else a chip is used in week t if (1) its estimate now
         >= RATIO x its normal value (a special week: a double or a blank week), and (2) its
         estimate now >= its estimate in each known week t+1..t+3 of the window. Fallback: when
         the weeks left in the window <= 2 x the chips left, condition (1) is dropped. If 2 chips
         pass, the one with the highest estimate / normal value is used. Ties: the order
         bench_boost, triple_captain, free_hit.
  ceiling  the best legal weeks with hindsight (the real gains): the upper limit.
  random   the mean gain of each chip over all its legal weeks: the value of a random week.
RATIO = 1.25, LOOKAHEAD = 4 (the new rule compares the weeks t+1..t+3), HORIZON = 1, fallback
2 x the chips left: fixed before the run, not tuned. (HORIZON was 4, then 2, then 1, only to remove
leaks found in the review, before any run.)

The decision (fixed before the run): the new rule is kept if (new - old) summed over 2022/23,
2023/24 and 2024/25 is > 0 AND new >= old in at least 2 of these 3 seasons. 2025/26 is shown but
does not decide (the new rule was made after the old rule failed in that season).
"""
import itertools
import json
import lzma
import os
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

import evaluate
import model
from build import TEAM_NAMES, fotmob_matches
from optimize import START, choose, selling_price

FPL = model.ROOT
OUT = os.path.join(evaluate.EVAL_DIR, "chip_test")
FC_FEATURES = os.path.join(FPL, "data", "processed", "fplcache_features.csv")  # final_test.py sets the final file
SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]
DECIDE = SEASONS[:3]
WEIGHTS = [1.0, 0.85, 0.72]
HORIZON = 1  # a moved match counts only in its own week (new dates were sometimes announced < 1 week before)
LOOKAHEAD = 4  # the new rule compares the weeks t+1..t+3
RATIO = 1.25
CHIPS = ("bench_boost", "triple_captain", "free_hit")  # also the order for ties
BUDGET = 100.0
UNLIMITED = {("2022-23", 17)}
TOP_UP = {("2025-26", 16): 5}
KEY = ["season", "gw", "fixture", "element"]
POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def windows(season):
    """The chip windows: [(first gw, last gw)]. Each window has one of each chip."""
    return [(1, 19), (20, 38)] if season >= "2025-26" else [(1, 38)]


def max_free(season):
    return 5 if season >= "2024-25" else 2


# The data ----------------------------------------------------------------------

def season_table(data, season):
    """One row for each player in each gameweek (the sums over his matches). pred: before the news."""
    rows = evaluate.season_rows(data, season)
    base = np.load(os.path.join(evaluate.EVAL_DIR, f"base_{season}_s0-1-2.npz"))
    if not (np.array_equal(base["fixture"], rows["fixture"]) and np.array_equal(base["element"], rows["element"])):
        raise ValueError(f"{season}: the saved baseline has other rows")
    official = pd.read_csv(os.path.join(FPL, "data", "processed", "players.csv"), low_memory=False,
                           usecols=[*KEY, "total_points"])
    rows = rows.merge(official, on=KEY, how="left", validate="one_to_one")
    t = rows[["gw", "code", "team", "minutes", "total_points"]].assign(pred=base["pred"], matches=1)
    return t.groupby(["gw", "code"], as_index=False).agg(
        club=("team", "last"), minutes=("minutes", "sum"), points=("total_points", "sum"), pred=("pred", "sum"),
        matches=("matches", "sum"))


def copies(season):
    """{gw: {code: {club, position, price, status, chance}}} from the fplcache copy of each gameweek."""
    fc = pd.read_csv(FC_FEATURES, usecols=["season", "gw", "fc_snapshot"])
    snaps = fc[fc["season"] == season].dropna().groupby("gw")["fc_snapshot"].unique()
    out = {}
    for gw, stamps in snaps.items():
        if len(stamps) != 1:
            raise ValueError(f"{season} GW{gw}: more than one copy")
        stamp = pd.Timestamp(stamps[0]).strftime("%Y%m%d_%H%M")
        with lzma.open(os.path.join(FPL, "data", "raw", "fplcache", season, f"GW{int(gw):02d}_{stamp}.json.xz")) as f:
            data = json.load(f)
        clubs = {t["id"]: TEAM_NAMES[t["name"]] for t in data["teams"]}
        out[int(gw)] = {int(e["code"]): {"club": clubs[e["team"]], "position": POSITIONS[e["element_type"]],
                                         "price": e["now_cost"] / 10, "status": e["status"],
                                         "chance": e.get("chance_of_playing_next_round")}
                        for e in data["elements"] if e["element_type"] in POSITIONS}  # not the managers (2024/25)
    return out


def club_matches(season):
    """{club: [(original round, final gameweek)]} of the season (FotMob rounds, match_ids.csv weeks)."""
    rounds = {int(m["id"]): int(m["round"]) for m in fotmob_matches(season)}
    m = pd.read_csv(os.path.join(FPL, "data", "processed", "match_ids.csv"))
    out = defaultdict(list)
    for r in m[m["season"] == season].itertuples():
        for club in (TEAM_NAMES[r.home], TEAM_NAMES[r.away]):
            out[club].append((rounds[int(r.fotmob_match)], int(r.gw)))
    return out


def known_matches(matches, t, w, club):
    """The matches of the club in week w (w >= t), as known at the deadline of week t.

    Week t: the real fixtures of the week (known at the deadline).
    A later week: a match that is not played yet counts in its original round, if that round is
    after t. A match whose original round is t or before (thus moved) counts in its new week only
    if the new week is before t + HORIZON (its new date is known some weeks before).
    """
    count = 0
    for r, g in matches[club]:
        if w == t:
            count += g == t
        elif g > t:
            count += (r == w) if r > t else (g == w and w < t + HORIZON)
    return count


# The points of one week ----------------------------------------------------------

def week_points(now, team, chip=None):
    """The real official points of the team in one week, with the automatic substitutions."""
    by = now.set_index("code")

    def points(c):
        return by.at[c, "points"] if c in by.index else 0

    def played(c):  # the substitutions: minutes, or a card with 0 minutes (the points are not 0)
        return c in by.index and (by.at[c, "minutes"] > 0 or by.at[c, "points"] != 0)

    def captain_played(c):  # the captain: a player with 0 minutes did not play
        return c in by.index and by.at[c, "minutes"] > 0

    position = team["positions"]
    if chip == "bench_boost":
        xi = list(team["starters"]) + list(team["bench"])
    else:
        xi, used = list(team["starters"]), set()
        for s in list(xi):
            if played(s):
                continue
            for b in team["bench"]:
                if b in used or not played(b) or (position[s] == "GK") != (position[b] == "GK"):
                    continue
                new = [b if c == s else c for c in xi]
                counts = pd.Series([position[c] for c in new]).value_counts()
                if all(low <= counts.get(p, 0) <= high for p, (low, high) in START.items()):
                    xi, used = new, used | {b}
                    break
    total = sum(points(c) for c in xi)
    extra = 2 if chip == "triple_captain" else 1
    if captain_played(team["captain"]):
        total += extra * points(team["captain"])
    elif captain_played(team["vice"]):
        total += extra * points(team["vice"])
    return total - 4 * team["hits"]


def estimates(info, squad, matches, t, w):
    """The chip estimates and the normal values for week w, at the deadline of week t.

    info: {code: {club, per_match (with the news), gone}} at the deadline of week t.
    """
    counts = {club: known_matches(matches, t, w, club) for club in {i["club"] for i in info.values()}}

    def value(code, normal):
        i = info[code]
        if i["gone"]:
            return 0.0
        return i["per_match"] * (1 if normal else counts[i["club"]])
    out = {}
    for normal in (False, True):
        mine = sorted((value(c, normal) for c in squad), reverse=True)
        best = sorted((value(c, normal) for c in info), reverse=True)
        out["normal" if normal else "now"] = {"bench_boost": sum(mine), "triple_captain": mine[0],
                                              "free_hit": sum(best[:11]) - sum(mine[:11])}
    return out


# The common path ------------------------------------------------------------------

def play(season):
    """The no-chip path, the real gain of each chip in each week, and the estimates at each deadline."""
    data, _ = evaluate.load()
    table = season_table(data, season)
    roster = copies(season)
    matches = club_matches(season)
    raw = {}  # {code: the last model prediction for one match, before the news}
    known = {}  # {code: the last known club, position, price} (for squad players who left)
    squad, bought, bank, free = [], {}, BUDGET, None
    gains, est = [], []
    for gw in range(1, 39):
        now = table[table["gw"] == gw]
        if now.empty:
            if free is not None:
                free = min(free + 1, max_free(season))
            continue
        if gw not in roster:
            raise ValueError(f"{season} GW{gw}: no fplcache copy")
        copy = roster[gw]
        saved_free = None
        if (season, gw) in UNLIMITED:
            saved_free, free = free, None
        if free is not None:
            free = max(free, TOP_UP.get((season, gw), 0))
        for code, c in copy.items():
            known[code] = c
        for r in now.itertuples():
            # A row at another club than the copy (a move after the deadline) is not used.
            if r.code in copy and copy[r.code]["club"] == r.club:
                raw[r.code] = r.pred / r.matches
        info, pool = {}, []
        for code in set(copy) | set(squad):
            c = known[code]
            gone = code not in copy
            chance = None if gone else c["chance"]
            per_match = 0.0 if gone else raw.get(code, 0.0) * (1 if chance is None else chance / 100)
            info[code] = {"club": c["club"], "per_match": per_match, "gone": gone}
            owned = code in squad
            buyable = not gone and c["status"] not in ("u", "n") and chance != 0
            if not owned and not buyable:
                continue
            future = [per_match * known_matches(matches, gw, gw + k, c["club"]) for k in range(len(WEIGHTS))]
            row = {"code": code, "club": c["club"], "position": c["position"], "price": c["price"],
                   "sell": selling_price(bought[code], c["price"]) if owned else np.nan,
                   "owned": owned, "buyable": buyable}
            row.update({f"pred_{k}": p for k, p in enumerate(future)})
            pool.append(row)
        pool = pd.DataFrame(pool)
        positions = pool.set_index("code")["position"].to_dict()
        normal = choose(pool, WEIGHTS, bank=bank, free_transfers=free)
        normal["positions"] = positions
        base = week_points(now, normal)
        row = {"season": season, "gw": gw, "points": base}
        if squad:  # the chips: not in the first week (no squad yet for the estimates)
            for chip in CHIPS:
                team = choose(pool, WEIGHTS, bank=bank, free_transfers=free, chip=chip)
                team["positions"] = positions
                row[chip] = week_points(now, team, chip) - base
            for w in range(gw, 39):
                e = estimates(info, squad, matches, gw, w)
                for chip in CHIPS:
                    est.append({"season": season, "t": gw, "w": w, "chip": chip,
                                "now": e["now"][chip], "normal": e["normal"][chip]})
        gains.append(row)
        # The path goes on with the normal team.
        prices = pool.set_index("code")
        for code in normal["sell"]:
            bank += prices.at[code, "sell"]
            del bought[code]
        for code in normal["buy"]:
            bank -= prices.at[code, "price"]
            bought[code] = prices.at[code, "price"]
        bank = round(bank, 1)
        if bank < 0:
            raise ValueError(f"{season} GW{gw}: the bank is {bank}")
        squad = normal["squad"]
        if saved_free is not None:  # the transfers of the unlimited week use the saved free transfers first
            free = min(max(saved_free - len(normal["buy"]), 0) + 1, max_free(season))
        else:
            free = 1 if free is None else min(max(free - len(normal["buy"]), 0) + 1, max_free(season))
        print(f"{season} GW{gw}: points {base}, " + ", ".join(f"{c} {row.get(c, float('nan')):+.0f}" for c in CHIPS),
              flush=True)
    return pd.DataFrame(gains), pd.DataFrame(est)


# The rules -------------------------------------------------------------------------

def legal_weeks(gains, start, end, chip):
    weeks = gains[(gains["gw"] >= start) & (gains["gw"] <= end) & gains[chip].notna()]["gw"]
    return [w for w in weeks if not (chip == "free_hit" and w == 1)]


def run_rule(name, gains, est, season):
    """The (week, chip) choices of a rule, week by week, with only the estimates known at each deadline."""
    picks = []
    e = est.set_index(["t", "w", "chip"])
    last_fh = False  # a Free Hit in the week before (also across the 2 windows)
    for start, end in windows(season):
        left = set(CHIPS)
        for t in sorted(gains["gw"]):
            if not (start <= t <= end):
                continue
            if not left or not legal_weeks(gains, t, t, CHIPS[0]):
                last_fh = False
                continue
            allowed = [c for c in CHIPS if c in left and not (c == "free_hit" and last_fh)]
            weeks_left = end - t + 1  # all the weeks: a blank week is not known early
            now = {c: e.at[(t, t, c), "now"] for c in allowed}
            ratio = {c: now[c] / e.at[(t, t, c), "normal"] if e.at[(t, t, c), "normal"] > 0
                     else (np.inf if now[c] > 0 else 0.0) for c in allowed}
            forced = len(left) >= weeks_left and bool(allowed)
            chosen = None
            if name == "old":
                later = range(t + 1, end + 1)
                for c in ("free_hit", "bench_boost", "triple_captain"):
                    if c in allowed and all(now[c] > e.at[(t, w, c), "now"] + 1e-9 for w in later):
                        chosen = c
                        break
                if chosen is None and forced:
                    chosen = allowed[0]  # the order bench_boost, triple_captain, free_hit
            else:
                if forced:
                    ok = allowed
                else:
                    known = range(t + 1, min(t + LOOKAHEAD - 1, end) + 1)
                    fallback = weeks_left <= 2 * len(left)
                    ok = [c for c in allowed
                          if (fallback or ratio[c] >= RATIO) and all(now[c] >= e.at[(t, w, c), "now"] for w in known)]
                if ok:  # the highest ratio; ties: the order of CHIPS
                    chosen = max(ok, key=lambda c: (ratio[c], -CHIPS.index(c)))
            if chosen:
                left.discard(chosen)
                picks.append((t, chosen))
            last_fh = chosen == "free_hit"
    return picks


def best_in_window(g, options, ban_fh=None):
    """The best (week, chip) set of one window with hindsight. ban_fh: a week where the Free Hit is not allowed."""
    best, best_picks = -np.inf, []
    weeks_fh = [w for w in options["free_hit"] if w != ban_fh]
    for weeks in itertools.product(options["bench_boost"], options["triple_captain"], weeks_fh):
        if len(set(weeks)) < len(weeks):
            continue
        value = sum(g.at[w, c] for w, c in zip(weeks, CHIPS))
        if value > best:
            best, best_picks = value, list(zip(weeks, CHIPS))
    return best, best_picks


def ceiling(gains, season):
    """The best legal weeks with hindsight (the real gains). No Free Hit in GW19 and GW20 together."""
    g = gains.set_index("gw")
    parts = [{c: legal_weeks(gains, a, b, c) for c in CHIPS} for a, b in windows(season)]
    results = [best_in_window(g, p) for p in parts]
    if len(results) == 2:
        fh = [dict((c, w) for w, c in r[1])["free_hit"] for r in results]
        if fh[1] == fh[0] + 1:  # a Free Hit in 2 weeks in a row: try both ways out
            a = [best_in_window(g, parts[0], ban_fh=fh[0]), results[1]]
            b = [results[0], best_in_window(g, parts[1], ban_fh=fh[1])]
            results = max(a, b, key=lambda r: r[0][0] + r[1][0])
    return sum(r[0] for r in results), [p for r in results for p in r[1]]


def score(gains, picks):
    g = gains.set_index("gw")
    return sum(g.at[w, c] for w, c in picks)


def main():
    with Pool(len(SEASONS)) as p:
        results = p.map(play, SEASONS)
    gains = pd.concat([r[0] for r in results], ignore_index=True)
    est = pd.concat([r[1] for r in results], ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    gains.to_csv(os.path.join(OUT, "chip_gains.csv"), index=False)
    est.to_csv(os.path.join(OUT, "chip_estimates.csv"), index=False)

    table = []
    for season in SEASONS:
        g = gains[gains["season"] == season].reset_index(drop=True)
        e = est[est["season"] == season]
        old, new = run_rule("old", g, e, season), run_rule("new", g, e, season)
        top, top_picks = ceiling(g, season)
        rand = sum(g[g["gw"].isin(legal_weeks(g, a, b, c))][c].mean() for a, b in windows(season) for c in CHIPS)
        table.append({"season": season, "path points": g["points"].sum(), "random": rand,
                      "old": score(g, old), "new": score(g, new), "ceiling": top})
        print(f"\n{season}")
        for name, picks in (("old", old), ("new", new), ("ceiling", top_picks)):
            gg = g.set_index("gw")
            print(f"  {name:8} " + ", ".join(f"GW{w} {c} {gg.at[w, c]:+.0f}" for w, c in sorted(picks)))
    t = pd.DataFrame(table).set_index("season")
    print("\nThe real points that the chips add in each season (the sum over the chips):")
    print(t.round(1).to_string())
    d = t.loc[DECIDE, "new"] - t.loc[DECIDE, "old"]
    keep = d.sum() > 0 and (d >= 0).sum() >= 2
    print(f"\nnew - old in {DECIDE}: {d.round(1).to_dict()}, sum {d.sum():+.1f}")
    print(f"Result (fixed before the run): {'KEEP the new rule' if keep else 'DROP the new rule'}")


if __name__ == "__main__":
    main()
