"""Test a change to the points model on 4 seasons, with rules fixed before the test.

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
  2022/23  train 2020/21-2021/22
  2023/24  train 2020/21-2022/23
  2024/25  train 2020/21-2023/24
  2025/26  train 2020/21-2024/25, only the gameweeks with injury news (GW4+), x the news
2026/27 is never used.

The seed groups: (0, 1, 2), (3, 4, 5), (6, 7, 8). The baseline of a group is the
1-part model with these 3 seeds and the component model with the first seed.

The scores of each gameweek (a double gameweek adds the 2 matches of a player):
  captain  the real points of the player with the top prediction
  top5     the mean real points of the 5 top predictions
  top20    the mean real points of the 20 top predictions
  sq_err   the mean squared error of the usual starters (p_start_6 >= 0.5)
The gain = candidate - baseline (baseline - candidate for sq_err). A gain > 0 is better.

The keep rule. Write the main score and its minimum gain (MIN_GAIN) before the test.
  1. the mean gain >= the minimum gain
  2. the mean gain > 2 standard errors (SE). The gains are paired by gameweek,
     and the mean of the seed groups is taken first.
  3. a gain > 0 in at least 3 of the 4 seasons
  4. a gain > 0 in each seed group
  5. no other score has a loss of more than 2 SE (the guards)
news_after=False (2025/26 only): the candidate is not multiplied by the injury news. The baseline always is.
A correction after the model (history=True) learns from the baseline of the
earlier test seasons. 2022/23 has no earlier test season. Thus such a test uses
only 2023/24-2025/26, and rule 3 needs 2 of the 3 seasons.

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
TESTS = [("2022-23", ("2020-21", "2021-22")),
         ("2023-24", ("2020-21", "2021-22", "2022-23")),
         ("2024-25", ("2020-21", "2021-22", "2022-23", "2023-24")),
         ("2025-26", ("2020-21", "2021-22", "2022-23", "2023-24", "2024-25"))]
GROUPS = ((0, 1, 2), (3, 4, 5), (6, 7, 8))
AA_GROUPS = ((9, 10, 11), (12, 13, 14), (15, 16, 17))  # other seeds for the A/A check only
SCORES = ("captain", "top5", "top20", "sq_err")
MIN_GAIN = {"captain": 0.20, "top20": 0.05}  # agreed with the user before the tests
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


def evaluate(name, candidate, main, history=False, groups=(0, 1, 2), news_after=True):
    """Test the candidate against the baseline. Print the scores and the keep rule. Returns True to keep.

    news_after=False: the 2025/26 prediction of the candidate is not multiplied by the news.
    Use it when the candidate has the news as a model input, so that the news does not count 2 times.
    """
    if main not in MIN_GAIN:
        raise ValueError(f"write the minimum gain of {main} in MIN_GAIN before the test")
    data, columns = load()
    fp = fingerprint()
    tests = TESTS[1:] if history else TESTS
    parts = []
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
                print(f"  {name}, {season}, seed group {g}: top20 gain {gain['top20'].mean():+.3f}", flush=True)
            past[season] = (rows, base)
    gws = pd.concat(parts, ignore_index=True)
    os.makedirs(EVAL_DIR, exist_ok=True)
    gws.to_csv(os.path.join(EVAL_DIR, f"{re.sub(r'[^A-Za-z0-9]+', '_', name)}_gws.csv"), index=False)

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

    # Check 2 (A/A): a candidate that is only the blend with other seeds (not used by the baseline)
    # must be dropped.
    def other_seeds(data, train, rows, columns, seeds, base, history):
        return baseline(data, columns, rows["season"].iloc[0], AA_GROUPS[GROUPS.index(seeds)], fp)

    print("\nCheck 2 (A/A). The candidate is the same blend with seeds 9-17 (no real change).")
    keep = evaluate("aa_check", other_seeds, "top20")
    print("  OK: the rule drops seed noise" if not keep else "  FAILED: the rule keeps a change that is only seed noise")


if __name__ == "__main__":
    main()
