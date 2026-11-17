"""Choose the FPL team: the squad, the transfers, the starters and the captain.

The main function is choose(). It gets a table of the players with their
predicted points for the next gameweeks, and the current squad. It returns the
best team for the next gameweek. It uses a solver for problems with yes/no
decisions (scipy.optimize.milp).

The decisions, for each player and each gameweek of the plan:
  squad    1 if he is in the 15
  start    1 if he is in the 11
  captain  1 if he is the captain (his points count 2 times)
  buy      1 if he comes in with a transfer
  sell     1 if he goes out with a transfer

The goal: the maximum of the predicted points of the plan. In each gameweek:
the points of the 11, plus the points of the captain one more time, plus a small
part of the points of the bench (the bench plays when a starter does not).
The later gameweeks have a smaller weight (their predictions are less sure).
Each transfer above the free transfers costs 4 points.

The rules:
  15 players: 2 GK, 5 DEF, 5 MID, 3 FWD. Not more than 3 from one club. (A squad
  that has 4 because a player moved club can keep them until the next transfer,
  as in FPL.)
  11 starters: 1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD. One captain, who starts.
  The money in the bank is never below 0. A sold player gives his selling price,
  a bought player costs his price now.
  The plan uses the free transfers of now in the first gameweek, and 1 free
  transfer in each later gameweek. Only the first gameweek of the plan is used.
  The plan is made again each gameweek.

The chips (the argument "chip" changes only the first gameweek of the plan):
  wildcard        unlimited free transfers, the new squad stays
  free_hit        unlimited free transfers for one gameweek: the plan has only that
                  gameweek, and the caller goes back to the old squad after it
  bench_boost     all 15 players score (the bench counts at full points)
  triple_captain  the captain scores 3 times
The caller decides when to use a chip.

Not in this version: the price changes during the plan.

Note: this script has no step that makes the predictions of the coming
gameweek yet (features.py makes rows only for the matches that are played).
"""
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

SQUAD = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
START = {"GK": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}  # (min, max) in the 11
CLUB_MAX = 3
SQUAD_SIZE, START_SIZE = 15, 11
HIT = 4  # points for each transfer above the free transfers
BENCH_WEIGHT = 0.1  # the part of the bench points that counts in the goal
POOL = 40  # the players kept for each position (the best predictions), plus the squad
CHEAP = 15  # and the cheapest players of each position (so that a cheap bench is possible)
VARS = ("squad", "start", "captain", "buy", "sell")
CHIPS = ("wildcard", "free_hit", "bench_boost", "triple_captain")


def selling_price(bought, now):
    """The FPL selling price: the purchase price plus half the rise, rounded down to 0.1."""
    if now <= bought:
        return now
    return bought + np.floor(round((now - bought) * 10, 6) / 2) / 10


def choose(pool, weights, bank, free_transfers=None, chip=None):
    """Choose the team for the next gameweek.

    pool: a table, one row for each player, with the columns
      code      the player ID
      club      his club
      position  GK, DEF, MID or FWD
      price     the price to buy him now
      sell      the price that he gives when sold (only for the players in the squad)
      owned     True if he is in the squad now
      buyable   False if he cannot be bought (for example, he left the league)
      pred_0, pred_1, ...  the predicted points in the next gameweeks (0 = the next one)
    weights: the weight of each gameweek of the plan, for example [1, 0.85, 0.72].
    bank: the money in the bank now.
    free_transfers: the free transfers now. None = no limit (the first squad).
    chip: None or one of CHIPS (for the first gameweek of the plan).

    Returns a dict: squad, starters, bench (in order: the GK first, then the
    outfield players by prediction), captain, vice (codes), buy, sell (codes),
    hits (the transfers above the free transfers), predicted (the goal value).
    """
    horizon = len(weights)
    preds = [f"pred_{t}" for t in range(horizon)]
    pool = pool.copy()
    owned_count = int(pool["owned"].sum())
    if owned_count not in (0, SQUAD_SIZE):
        raise ValueError(f"the squad has {owned_count} players, not {SQUAD_SIZE}")
    if owned_count == 0 and free_transfers is not None:
        raise ValueError("a first squad needs free_transfers=None")
    if chip is not None and chip not in CHIPS:
        raise ValueError(f"unknown chip {chip}")
    if chip in ("wildcard", "free_hit"):
        free_transfers = None  # unlimited transfers in the first gameweek
    if chip == "free_hit":
        weights = weights[:1]  # the squad goes back after one gameweek

    # First a smaller problem: the squad, the best and the cheapest players of each position.
    # If it has no solution, the problem with all the players.
    pool["total"] = sum(w * pool[p] for w, p in zip(weights, preds))
    buyable = pool[pool["buyable"]]
    keep = set(buyable.sort_values(["total", "code"], ascending=False).groupby("position").head(POOL)["code"])
    keep |= set(buyable.sort_values(["price", "code"]).groupby("position").head(CHEAP)["code"])
    small = pool[pool["owned"] | pool["code"].isin(keep)].reset_index(drop=True)
    team = solve(small, weights, bank, free_transfers, chip)
    if team is None and len(small) < len(pool):
        team = solve(pool.reset_index(drop=True), weights, bank, free_transfers, chip)
    if team is None:
        raise ValueError("the solver found no team")
    return team


def solve(pool, weights, bank, free_transfers, chip=None):
    """The MILP of choose() for these players. None if there is no team within the rules."""
    horizon = len(weights)
    preds = [f"pred_{t}" for t in range(horizon)]
    n = len(pool)

    def var(name, t, i):
        return (t * len(VARS) + VARS.index(name)) * n + i

    hit0 = horizon * len(VARS) * n  # the hit counts: one for each gameweek
    moved0 = hit0 + horizon  # 1 if the gameweek has one or more transfers
    size = moved0 + horizon
    goal = np.zeros(size)
    lower, upper = np.zeros(size), np.ones(size)
    integer = np.ones(size)
    upper[hit0:moved0] = np.inf
    rows, lo, hi = [], [], []

    def add(coefs, low, high):
        rows.append(coefs)
        lo.append(low)
        hi.append(high)

    owned = pool["owned"].to_numpy(dtype=float)
    price, sell = pool["price"].to_numpy(dtype=float), pool["sell"].fillna(pool["price"]).to_numpy(dtype=float)
    for t in range(horizon):
        pred = pool[preds[t]].to_numpy(dtype=float)
        w = weights[t]
        for i in range(n):
            # The goal is a minimum, so the points have a minus sign.
            boost = t == 0 and chip == "bench_boost"  # all 15 count at full points
            goal[var("squad", t, i)] = -w * (1 if boost else BENCH_WEIGHT) * pred[i]
            goal[var("start", t, i)] = 0 if boost else -w * (1 - BENCH_WEIGHT) * pred[i]
            goal[var("captain", t, i)] = -w * pred[i] * (2 if t == 0 and chip == "triple_captain" else 1)
            # A squad player cannot be bought back in the plan (his selling price would change).
            if not pool.at[i, "buyable"] or owned[i]:
                upper[var("buy", t, i)] = 0
            # The squad changes only by transfers: squad(t) = squad(t-1) + buy - sell.
            coefs = {var("squad", t, i): 1, var("buy", t, i): -1, var("sell", t, i): 1}
            if t > 0:
                coefs[var("squad", t - 1, i)] = -1
                add(coefs, 0, 0)
            else:
                add(coefs, owned[i], owned[i])
            add({var("buy", t, i): 1, var("sell", t, i): 1}, 0, 1)
            add({var("buy", t, i): 1, moved0 + t: -1}, -1, 0)  # a buy means a transfer in this gameweek
            add({var("start", t, i): 1, var("squad", t, i): -1}, -1, 0)  # a starter is in the squad
            add({var("captain", t, i): 1, var("start", t, i): -1}, -1, 0)  # the captain starts
        goal[hit0 + t] = w * HIT
        add({var("squad", t, i): 1 for i in range(n)}, SQUAD_SIZE, SQUAD_SIZE)
        add({var("start", t, i): 1 for i in range(n)}, START_SIZE, START_SIZE)
        add({var("captain", t, i): 1 for i in range(n)}, 1, 1)
        for pos, count in SQUAD.items():
            idx = np.flatnonzero(pool["position"] == pos)
            add({var("squad", t, i): 1 for i in idx}, count, count)
            low, high = START[pos]
            add({var("start", t, i): 1 for i in idx}, low, high)
        # A club with more than 3 squad players now (a club move): allowed only with no transfer.
        for _, idx in pool.groupby("club").indices.items():
            extra = max(int(owned[idx].sum()) - CLUB_MAX, 0)
            coefs = {var("squad", t, i): 1 for i in idx}
            if extra:
                coefs[moved0 + t] = extra
            add(coefs, 0, CLUB_MAX + extra)
        # The bank after all the transfers up to gameweek t is not below 0.
        coefs = {}
        for tau in range(t + 1):
            for i in range(n):
                coefs[var("sell", tau, i)] = sell[i]
                coefs[var("buy", tau, i)] = -price[i]
        add(coefs, -bank, np.inf)
        # The hits: the transfers above the free transfers.
        free = free_transfers if t == 0 else 1
        if free_transfers is None and t == 0:
            upper[hit0 + t] = 0
        else:
            coefs = {var("buy", t, i): 1 for i in range(n)}
            coefs[hit0 + t] = -1
            add(coefs, -np.inf, free)

    a = lil_matrix((len(rows), size))
    for r, coefs in enumerate(rows):
        for j, v in coefs.items():
            a[r, j] = v
    result = milp(goal, integrality=integer, bounds=Bounds(lower, upper),
                  constraints=LinearConstraint(a.tocsr(), lo, hi), options={"time_limit": 120})
    if result.status == 2:  # no solution within the rules
        return None
    if result.status != 0:
        raise ValueError(f"the solver did not finish: {result.message}")
    x = np.round(result.x).astype(int)

    def chosen(name):
        return pool.loc[[i for i in range(n) if x[var(name, 0, i)]]]

    squad, starters = chosen("squad"), chosen("start")
    captain = chosen("captain")["code"].iloc[0]
    others = starters[starters["code"] != captain].sort_values(["pred_0", "code"], ascending=False)
    bench = squad[~squad["code"].isin(starters["code"])]
    bench = pd.concat([bench[bench["position"] == "GK"],
                       bench[bench["position"] != "GK"].sort_values(["pred_0", "code"], ascending=False)])
    return {"squad": list(squad["code"]), "starters": list(starters["code"]), "bench": list(bench["code"]),
            "captain": captain, "vice": others["code"].iloc[0],
            "buy": list(chosen("buy")["code"]), "sell": list(chosen("sell")["code"]),
            "hits": int(x[hit0]), "predicted": -result.fun}
