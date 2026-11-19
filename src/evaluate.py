"""Test a change to the points model on 5 seasons, with rules fixed before the test.

Usage:
  .venv/bin/python src/evaluate.py    make the baseline predictions (saved) and run the checks

A change (a "candidate") is a function. A test script imports this file and calls
evaluate(name, candidate, main). The baseline is the blend of model.py.
The candidate is called as candidate(data=, train=, rows=, columns=, seeds=, base=, history=):
  data     all the rows of 2020/21-2025/26 (do not change it in place)
  train    the train seasons of this test
  rows     the rows of the test season
  columns  the inputs of the model
  seeds    the seeds of the seed group
  base     the baseline prediction for rows (same seeds), before the injury news
  history  {season: (rows, base)} of the earlier test seasons (out-of-sample baseline)
It returns the prediction for rows, before the injury news.

The test seasons. Each one trains only on the seasons before it. The trees are
chosen on the last of those seasons (model.TRAIN is set to the train seasons):
  2021/22  train 2020/21 (GW6+). The trees are chosen on 2020/21 GW26-38 (model.ONE_SEASON_SPLIT)
  2022/23  train 2020/21-2021/22
  2023/24  train 2020/21-2022/23
  2024/25  train 2020/21-2023/24
  2025/26  train 2020/21-2024/25, only the gameweeks with injury news (GW4+), x the news
2026/27 is never used.

The seed groups: 6 groups of 3 seeds, (0, 1, 2) to (15, 16, 17), the same for the baseline and
the candidate. The baseline of a group is the 1-part model with these 3 seeds and the component
model with the first seed. The A/A check uses the seeds 18-35 (AA_GROUPS).

The main score (main="squad", the rule since 2026-11-19): the real points of a legal squad.
  For each gameweek, a new "free hit" squad from the prediction (the FPL Bench rule, as
  bench_compare in the scratchpad): the players of the fplcache copy at the deadline (club,
  position, price, status, chance; status "u"/"n" or chance 0 cannot be bought), the
  prediction of the player's rows of the gameweek (a double gameweek: the sum) x the chance
  of the copy (all seasons, the same for the baseline and the candidate; news_after=False:
  the candidate is not multiplied), 0 for a row at another club than the copy and for a
  player with no row. optimize.choose(): 100.0, 2 GK 5 DEF 5 MID 3 FWD, max 3 for each club,
  11 starters, a captain. chip_test.week_points(): the official points (total_points), the
  automatic substitutions, the vice-captain if the captain has 0 minutes. No transfers, no chips.
  The gain of a gameweek = candidate squad points - baseline squad points (the mean of the
  seed groups). All the gameweeks of the 5 test seasons with a copy.
  The standard error (SE) uses blocks of near gameweeks in each season (their gains are not
  independent): SE = sqrt(k/(k-1) x sum((block sum - block size x mean)^2)) / n, k blocks,
  n gameweeks. A last block of fewer than 3 gameweeks joins the one before. The SE is the larger
  of the SE with blocks of 5 and of 10 gameweeks (SQUAD_BLOCKS).
  The result (fixed before the test, all 6 seed groups):
    BETTER      mean - 2 SE > 0 and a gain > 0 in 3 or more of the 5 seasons
    WORSE       mean + 2 SE < 0
    CAN'T TELL  else (the test cannot see a difference of this size: not a failure)
  A run with fewer seed groups is a quick look: its result is never BETTER.
  The result is also printed without the gameweeks that lost a match after the deadline (LOST).
  The old scores below are printed, but do not decide.
  Known limits: a match that was postponed after the deadline has no rows, so its players are
  never chosen (the same rule for both models, see LOST). 2021/22 trains on one season only.
  2022/23 GW7 (no matches) is not in the test.

The old scores of each gameweek (a double gameweek adds the 2 matches of a player):
  captain  the real points of the player with the top prediction
  top5     the mean real points of the 5 top predictions
  top20    the mean real points of the 20 top predictions
  sq_err   the mean squared error of the usual starters (p_start_6 >= 0.5)
The gain = candidate - baseline (baseline - candidate for sq_err). A gain > 0 is better.

The old keep rule (main="top20" or "captain"; used before 2026-11-19). Write the main score and
its minimum gain (MIN_GAIN) before the test.
  1. the mean gain >= the minimum gain
  2. the mean gain > 2 standard errors (SE). The gains are paired by gameweek,
     and the mean of the seed groups is taken first.
  3. a gain > 0 in all the seasons but one
  4. a gain > 0 in each seed group
  5. no other score has a loss of more than 2 SE (the guards)
news_after=False (2025/26 only): the candidate is not multiplied by the injury news. The baseline always is.
A correction after the model (history=True) learns from the baseline of the
earlier test seasons. 2021/22 has no earlier test season. Thus such a test uses
only 2022/23-2025/26.

Saved (models/eval/):
  base_<season>_s<seeds>.npz   the blend predictions of a seed group. They are made
                               again when features.csv, players.csv or model.py change.
  <name>_gws.csv               the gains of each gameweek and seed group of a test
"""
import contextlib
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd

import model

EVAL_DIR = os.path.join(model.ROOT, "models", "eval")
LOCKED = "2026-27"  # the final test season: never used
TESTS = [("2021-22", ("2020-21",)),
         ("2022-23", ("2020-21", "2021-22")),
         ("2023-24", ("2020-21", "2021-22", "2022-23")),
         ("2024-25", ("2020-21", "2021-22", "2022-23", "2023-24")),
         ("2025-26", ("2020-21", "2021-22", "2022-23", "2023-24", "2024-25"))]
GROUPS = tuple(tuple(range(i, i + 3)) for i in range(0, 18, 3))  # 6 groups: (0, 1, 2) ... (15, 16, 17)
AA_GROUPS = tuple(tuple(range(i, i + 3)) for i in range(18, 36, 3))  # other seeds for the A/A check only
AA_SPLITS = 10  # the A/A check: the 12 groups split in 10 fixed ways into a "baseline" and a "candidate"
SCORES = ("captain", "top5", "top20", "sq_err")
MIN_GAIN = {"captain": 0.20, "top20": 0.05}  # agreed with the user before the tests (the old rule)
SQUAD_BLOCKS = (5, 10)  # gameweeks in each block of the SE of the squad score (the larger SE is used)
# The gameweeks that lost a match after the deadline (features.py, and 2 with a copy older than
# features.FRESH: 2021/22 GW13 Burnley-Spurs, snow; 2023/24 GW17 Bournemouth-Luton, stopped).
LOST = {("2021-22", 13), ("2021-22", 16), ("2021-22", 17), ("2021-22", 20), ("2021-22", 21),
        ("2021-22", 22), ("2023-24", 17), ("2024-25", 15)}
KEY = ["season", "gw", "fixture", "element"]
COMPONENT_COLS = set(model.PLAYER_COMPONENT_COLS) | {"dc_hit"}  # targets, not inputs


def load():
    """All the rows before 2026/27 (with the component targets) and the model inputs."""
    data = model.load_with_components()
    data = data[data["season"] < LOCKED].reset_index(drop=True)
    columns = [c for c in data.columns if c not in model.IDS and c not in COMPONENT_COLS]
    return data, columns


def season_rows(data, season):
    return data[data["season"] == season].reset_index(drop=True)


def fingerprint():
    """The md5 of the files that the baseline depends on."""
    h = hashlib.md5()
    for path in (model.FEATURES, model.PLAYERS, model.__file__):
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


@contextlib.contextmanager
def train_seasons(train):
    """model.fit chooses the trees on model.TRAIN[-1]: set model.TRAIN to the train seasons."""
    saved = model.TRAIN
    model.TRAIN = list(train)
    try:
        yield
    finally:
        model.TRAIN = saved


def blend(data, train, rows, columns, seeds):
    """The blend of model.py, trained on the train seasons. The prediction for rows, before the news."""
    with train_seasons(train):
        train_rows = data[data["season"].isin(train)]
        ones = model.one_part_ensemble(train_rows, columns, seeds)
        comp = model.component_model(train_rows, columns, seed=seeds[0])
    one_part = np.mean([m.predict(rows[columns]) for m, _ in ones], axis=0)
    return model.BLEND_WEIGHT * one_part + (1 - model.BLEND_WEIGHT) * model.predict_component(comp, rows, columns)


def baseline(data, columns, season, seeds, fp):
    """The saved blend prediction of a test season and seeds. Make it if it is missing or old."""
    rows = season_rows(data, season)
    path = os.path.join(EVAL_DIR, f"base_{season}_s{'-'.join(map(str, seeds))}.npz")
    if os.path.exists(path):
        saved = np.load(path)
        if (str(saved["fingerprint"]) == fp and np.array_equal(saved["fixture"], rows["fixture"])
                and np.array_equal(saved["element"], rows["element"])):
            return saved["pred"]
    print(f"Blend {season}, seeds {seeds}: training", flush=True)
    pred = blend(data, dict(TESTS)[season], rows, columns, seeds)
    os.makedirs(EVAL_DIR, exist_ok=True)
    temp = f"{path}.tmp.npz"
    np.savez(temp, pred=pred, fixture=rows["fixture"].to_numpy(), element=rows["element"].to_numpy(),
             fingerprint=fp)
    os.replace(temp, path)  # a stopped run leaves no half-written file
    return pred


def gw_scores(rows, pred, news_after=True):
    """The scores of each gameweek. The 2025/26 rows use only the gameweeks with news, x the news.

    news_after=False does not multiply by the news (for a candidate that already has the news as an input).
    The gameweeks are the same. The baseline always uses news_after=True.
    """
    if rows["news_chance"].notna().any():
        if news_after:
            pred = model.with_news(rows, pred)
        keep = rows["gw"].isin(rows.loc[rows["news_chance"].notna(), "gw"].unique()).to_numpy()
        rows, pred = rows[keep], pred[keep]
    t = model.TARGET
    by_player = rows[["gw", "code", t]].assign(pred=pred).groupby(["gw", "code"], as_index=False).sum()
    ranked = by_player.sort_values(["pred", "code"], ascending=False, kind="stable").groupby("gw")
    out = pd.DataFrame({f"top{k}" if k > 1 else "captain": ranked.head(k).groupby("gw")[t].mean()
                        for k in (1, 5, 20)})
    starters = (rows["p_start_6"] >= 0.5).to_numpy()
    real = rows[t].to_numpy()
    out["sq_err"] = pd.Series((real[starters] - pred[starters]) ** 2).groupby(rows["gw"].to_numpy()[starters]).mean()
    return out[list(SCORES)]


def squad_gws(data, season, preds):
    """The real points of the free-hit squad of each gameweek, for each prediction (see the docstring).

    preds: {name: (prediction for season_rows(data, season) before the news, x the chance: True/False)}.
    Returns a DataFrame: gw, and one column for each name.
    """
    import chip_test  # here, because chip_test imports this file
    from optimize import choose
    rows = season_rows(data, season)
    official = pd.read_csv(model.PLAYERS, usecols=[*KEY, "total_points"], low_memory=False)
    rows = rows[[*KEY, "code", "team", "minutes"]].merge(official, on=KEY, how="left", validate="one_to_one")
    if rows["total_points"].isna().any():
        raise ValueError(f"{season}: rows with no official points")
    if rows.groupby(["gw", "code"])["team"].nunique().max() > 1:
        raise ValueError(f"{season}: a player has rows at 2 clubs in one gameweek (not handled)")
    for name, (pred, _) in preds.items():
        rows[name] = pred
    table = rows.groupby(["gw", "code"], as_index=False).agg(
        club=("team", "last"), minutes=("minutes", "sum"), points=("total_points", "sum"),
        **{name: (name, "sum") for name in preds})
    roster = chip_test.copies(season)
    out = []
    for gw, now in table.groupby("gw"):
        if gw not in roster:
            print(f"  {season} GW{gw}: no fplcache copy, not used")
            continue
        here = now.set_index("code")
        pool = []
        for code, c in roster[gw].items():
            chance = c["chance"]
            same = code in here.index and here.at[code, "club"] == c["club"]
            player = {"code": code, "club": c["club"], "position": c["position"], "price": c["price"],
                      "sell": np.nan, "owned": False, "buyable": c["status"] not in ("u", "n") and chance != 0}
            for name, (_, times_chance) in preds.items():
                factor = 1.0 if chance is None or not times_chance else chance / 100
                player[name] = here.at[code, name] * factor if same else 0.0
            pool.append(player)
        pool = pd.DataFrame(pool)
        pool = pool[pool["buyable"]].reset_index(drop=True)
        positions = pool.set_index("code")["position"].to_dict()
        row = {"gw": gw}
        for name in preds:
            team = choose(pool.assign(pred_0=pool[name]), [1.0], bank=chip_test.BUDGET)
            team["positions"] = positions
            row[name] = chip_test.week_points(now, team)
        out.append(row)
    return pd.DataFrame(out)


def block_se(by_gw, size):
    """The SE of the mean of by_gw (Series on season, gw) with blocks of near gameweeks in each season."""
    mean, sums, sizes = by_gw.mean(), [], []
    for _, part in by_gw.groupby(level="season"):
        block = np.arange(len(part)) // size
        if len(part) % size and len(part) % size < 3 and block.max() > 0:
            block[block == block.max()] -= 1
        for b in np.unique(block):
            sums.append(part.to_numpy()[block == b].sum())
            sizes.append((block == b).sum())
    sums, sizes = np.array(sums), np.array(sizes)
    k = len(sums)
    return np.sqrt(k / (k - 1) * ((sums - sizes * mean) ** 2).sum()) / len(by_gw)


def squad_decide(by_gw, final=True):
    """(result, mean, SE, the mean of each season) of the squad gains (Series on season, gw)."""
    mean = by_gw.mean()
    se = max(block_se(by_gw, size) for size in SQUAD_BLOCKS)
    seasons = by_gw.groupby(level="season").mean()
    if final and mean - 2 * se > 0 and (seasons > 0).sum() >= 3:
        result = "BETTER"
    elif mean + 2 * se < 0:
        result = "WORSE"
    else:
        result = "CAN'T TELL"
    return result, mean, se, seasons


def squad_result(gws, groups):
    """Print the squad score and its result (BETTER, WORSE, CAN'T TELL). gws: season, gw, group, squad."""
    final = sorted(set(groups)) == list(range(len(GROUPS)))  # all 6 different seed groups
    by_gw = gws.groupby(["season", "gw"])["squad"].mean()  # the mean of the seed groups
    result, mean, se, seasons = squad_decide(by_gw, final)
    group_means = gws.groupby("group")["squad"].mean()
    print(f"  squad points (main score): gain {mean:+.3f} a gameweek, 2 SE {2 * se:.3f} "
          f"({len(by_gw)} gameweeks, blocks of {SQUAD_BLOCKS} gameweeks). A season: {38 * mean:+.1f} points.")
    print("    by season: " + " ".join(f"{s} {v:+.2f}" for s, v in seasons.items())
          + " | by seed group: " + " ".join(f"{g} {v:+.2f}" for g, v in group_means.items()))
    keep = ~by_gw.index.isin(list(LOST))
    other, m2, se2, _ = squad_decide(by_gw[keep], final)
    print(f"    without the {int((~keep).sum())} gameweeks that lost a match after the deadline: "
          f"{m2:+.3f}, 2 SE {2 * se2:.3f} -> {other}")
    print(f"    a rough guide: a true gain below about {2.8 * se:.2f} a gameweek is often CAN'T TELL")
    if not final:
        print("  (a quick run with fewer seed groups: never BETTER, not a final result)")
    print(f"  Result: {result}")
    return result


def evaluate(name, candidate, main, history=False, groups=tuple(range(len(GROUPS))), news_after=True):
    """Test the candidate against the baseline. Print the scores and the keep rule. Returns True to keep.

    news_after=False: the 2025/26 prediction of the candidate is not multiplied by the news.
    Use it when the candidate has the news as a model input, so that the news does not count 2 times.
    """
    if main != "squad" and main not in MIN_GAIN:
        raise ValueError(f"write the minimum gain of {main} in MIN_GAIN before the test")
    data, columns = load()
    fp = fingerprint()
    tests = TESTS[1:] if history else TESTS
    parts, squad_parts = [], []
    for g in groups:
        past = {}
        for season, train in TESTS:
            rows = season_rows(data, season)
            base = baseline(data, columns, season, GROUPS[g], fp)
            if (season, train) in tests:
                with train_seasons(train):
                    pred = candidate(data=data, train=list(train), rows=rows, columns=columns, seeds=GROUPS[g],
                                     base=base.copy(), history=dict(past))
                pred = np.asarray(pred, dtype=float)
                if pred.shape != base.shape or not np.isfinite(pred).all():
                    raise ValueError(f"{name}: the prediction for {season} has a wrong shape or a missing value")
                gain = gw_scores(rows, pred, news_after) - gw_scores(rows, base)
                gain["sq_err"] = -gain["sq_err"]
                parts.append(gain.rename_axis("gw").reset_index().assign(season=season, group=g))
                text = f"top20 gain {gain['top20'].mean():+.3f}"
                if main == "squad":
                    sq = squad_gws(data, season, {"base": (base, True), "cand": (pred, news_after)})
                    squad_parts.append(pd.DataFrame({"season": season, "gw": sq["gw"], "group": g,
                                                     "squad": sq["cand"] - sq["base"],
                                                     "squad_base": sq["base"]}))
                    text = f"squad gain {(sq['cand'] - sq['base']).mean():+.2f}, " + text
                print(f"  {name}, {season}, seed group {g}: {text}", flush=True)
            past[season] = (rows, base)
    gws = pd.concat(parts, ignore_index=True)
    os.makedirs(EVAL_DIR, exist_ok=True)
    gws.to_csv(os.path.join(EVAL_DIR, f"{re.sub(r'[^A-Za-z0-9]+', '_', name)}_gws.csv"), index=False)
    if main == "squad":
        squad = pd.concat(squad_parts, ignore_index=True)
        squad.to_csv(os.path.join(EVAL_DIR, f"{re.sub(r'[^A-Za-z0-9]+', '_', name)}_squad_gws.csv"), index=False)

    by_gw = gws.groupby(["season", "gw"])[list(SCORES)].mean()  # the mean of the seed groups
    n = len(by_gw)
    need = len(tests) - 1
    print(f"\n{name}: {n} gameweeks, {len(tests)} seasons, seed groups {list(groups)}. "
          f"Gain = candidate - baseline (> 0 is better). "
          f"News multiplication on the candidate: {'yes' if news_after else 'NO'} (the baseline: yes).")
    print(f"  {'score':8}{'gain':>9}{'SE':>8}{'2 SE':>8}{'min gain':>10}  better: seasons, seed groups")
    stats = {}
    for s in SCORES:
        mean, se = by_gw[s].mean(), by_gw[s].std() / np.sqrt(n)
        seasons = by_gw[s].groupby(level="season").mean()
        group_means = gws.groupby("group")[s].mean()
        stats[s] = (mean, se, (seasons > 0).sum(), (group_means > 0).all())
        print(f"  {s:8}{mean:+9.4f}{se:8.4f}{2 * se:8.3f}{MIN_GAIN.get(s, '-'):>10}  "
              f"{(seasons > 0).sum()} of {len(seasons)}, {(group_means > 0).sum()} of {len(group_means)}   "
              + " ".join(f"{k} {v:+.3f}" for k, v in seasons.items()))
    if main == "squad":
        print("  (the scores above do not decide)")
        if len(groups) < len(GROUPS):
            print("  (a quick run with fewer seed groups: not a final result)")
        return squad_result(squad, groups) == "BETTER"
    mean, se, seasons_better, groups_better = stats[main]
    checks = {f"1. {main} gain >= {MIN_GAIN[main]}": mean >= MIN_GAIN[main],
              f"2. {main} gain > 2 SE": mean > 2 * se,
              f"3. {main} better in {need} of {len(tests)} seasons": seasons_better >= need,
              f"4. {main} better in each seed group": groups_better}
    for s in SCORES:
        if s != main:
            checks[f"5. guard {s}: no loss > 2 SE"] = stats[s][0] >= -2 * stats[s][1]
    for text, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")
    keep = all(checks.values())
    if len(groups) < len(GROUPS):
        print("  (a quick run with fewer seed groups: not a final result)")
    print(f"  Result: {'KEEP' if keep else 'DROP'}")
    return keep


def main():
    data, columns = load()
    fp = fingerprint()
    for seeds in GROUPS + AA_GROUPS:
        for season, _ in TESTS:
            baseline(data, columns, season, seeds, fp)

    # Check 1: seed group 0 on 2025/26 is the blend in models/ensemble/ (the same seasons and seeds).
    with open(os.path.join(model.ENSEMBLE_DIR, "manifest.json"), encoding="utf-8") as f:
        if json.load(f)["columns"] != columns:
            raise ValueError("models/ensemble/ does not use the inputs of features.csv")
    rows = season_rows(data, model.VALID)
    diff = np.abs(baseline(data, columns, model.VALID, GROUPS[0], fp) - model.predict_blend(rows)).max()
    print(f"\nCheck 1. Baseline (2025/26, seed group 0) minus models/ensemble/: max difference {diff:.2e}")
    print("  OK: the same model" if diff < 1e-9 else "  NOT THE SAME: models/ensemble/ is from older code or data")

    # Check 2 (A/A). No real change: the same blend with other seeds. The squad points of each of the
    # 12 seed groups, then 10 fixed splits into a "baseline" (6 groups) and a "candidate" (6 groups).
    # Each split must give CAN'T TELL. A few false results can come by chance: count both directions.
    print(f"\nCheck 2 (A/A). The 12 seed groups (seeds 0-35), split in {AA_SPLITS} fixed ways (no real change).")
    seeds = GROUPS + AA_GROUPS
    points = []
    for season, _ in TESTS:
        preds = {str(i): (baseline(data, columns, season, s, fp), True) for i, s in enumerate(seeds)}
        points.append(squad_gws(data, season, preds).assign(season=season).set_index(["season", "gw"]))
    points = pd.concat(points)
    points.to_csv(os.path.join(EVAL_DIR, "aa_squad_points.csv"))
    rng = np.random.default_rng(0)
    splits = [np.arange(len(seeds))] + [rng.permutation(len(seeds)) for _ in range(AA_SPLITS - 1)]
    counts = {"BETTER": 0, "WORSE": 0, "CAN'T TELL": 0}
    for i, order in enumerate(splits):
        base = points[[str(j) for j in order[:len(GROUPS)]]].to_numpy().mean(axis=1)
        cand = points[[str(j) for j in order[len(GROUPS):]]].to_numpy().mean(axis=1)
        result, mean, se, _ = squad_decide(pd.Series(cand - base, index=points.index))
        counts[result] += 1
        print(f"  split {i}: gain {mean:+.3f} a gameweek, 2 SE {2 * se:.3f} -> {result}")
    print(f"  {counts}")
    print("  OK: no false result" if counts["CAN'T TELL"] == len(splits)
          else "  NOTE: false results. 2 or more of 10: review the SE (the splits share data, so this is not proof).")


if __name__ == "__main__":
    main()
