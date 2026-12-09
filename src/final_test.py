"""The final test on 2026/27. Run it ONE time for each output folder. After it, never choose a setting with 2026/27.

Second run (2026-12-09, GW1-14): the first run (2026-11-21, GW1-10) is in models/eval/final_test/. This run
tests the model of master on 2026-12-09 (v4 without the Transfermarkt inputs) on GW1-14. No setting was chosen
with 2026/27 between the two runs. GW11-14 are new to the model: the script also shows them alone
(information only, 4 gameweeks are too few for a result). The rule below is the same, now on GW1-14.

Before the run (in this order):
  .venv/bin/python src/fetch.py --fplcache --final       the fplcache copies of the finished 2026/27 gameweeks
  .venv/bin/python src/fplcache_features.py --final      -> data/processed/fplcache_features_final.csv
  .venv/bin/python src/next_features.py --final          -> data/processed/next_features_final.pkl
Usage:
  .venv/bin/python src/final_test.py

What it does: each model trains ONE time on 2020/21-2025/26 (no new training inside 2026/27) and predicts
each finished 2026/27 gameweek with the data known before its deadline (as in the walk-forward test).
v4 (next_model.DEFAULT_SUBSET, the stack) takes its stack weights from the test seasons 2021/22-2025/26,
as the walk-forward test of step2 does. 6 seed groups (evaluate.GROUPS) for v4 and v3.

The models:
  v4       the v4 stack of master (news inside: not x the chance)
  v3       the blend of model.py (evaluate.baseline), x the chance of the copy
  ep_next  FPL's own expected points before the deadline (fc_ep_next, for one match; not x the chance)
  last5    the mean FPL points of the last 5 matches that the player played (minutes > 0) before the
           deadline, from 2020/21; 0 with no match; x the chance
Information only (they do not decide): actual (the squad chosen with the actual points: near the best
squad, but the choice gives the bench a small weight), and the FPL average and highest score of each
gameweek (real managers cannot use a free hit each week).
The gameweeks: GW1-14 only (fixed before the run). All must be finished and have an fplcache copy.
Known limits (the same as in the training seasons): the matches of a gameweek use their final kickoff
times (features.py league_known, rule 2), and the odds have no time of each quote (the cutoff of
next_features.conservative_odds_time is used).

THE RULE (written before the run): the main score is the real points of the free-hit squad of each
gameweek (evaluate.squad_gws: 100.0, 2/5/5/3, max 3 for each club, captain x2, the FPL bench rule).
For v4 and v3: the mean of the 6 seed groups in each gameweek. For each rival X (v3, ep_next, last5):
  d = v4 - X in each gameweek, mean m, SE = the larger of sd(d)/sqrt(n) and evaluate.block_se(d, 2).
  BETTER: m - 2 SE > 0. WORSE: m + 2 SE < 0. Else CAN'T TELL.
The limit: with 14 gameweeks, 2 SE is about 5-8 points, so only a large gap can be BETTER or WORSE.

FPLBench (fplbench.com, information only): 19 public models in a game with similar rules (a free-hit squad each
gameweek, 100.0, 2/5/5/3, max 3 for each club, captain x2, automatic substitutions, official points), with their
predictions taken in the 24 hours before each deadline. The script shows the rank of our models among
them. Check: FPLBench also scores the official FPL ep_next (786 after GW14). If our ep_next total is near it, our
squad score and theirs agree; the gap shows how much our optimizer and data change a total.

Output: models/eval/final_test_gw14/gws.csv (each gameweek, each model and seed group) and summary.json.
First the script makes all the predictions and shows no score. Then it writes models/eval/final_test_gw14/started
and only after that it scores. The script stops if "started" exists (the test is done one time only).
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

import chip_test
import evaluate
import fplcache_features
import model
import next_features
import next_model

FINAL = "2026-27"
OUT = os.path.join(evaluate.EVAL_DIR, "final_test_gw14")
SUMMARY = os.path.join(OUT, "summary.json")
STARTED = os.path.join(OUT, "started")
GAMEWEEKS = list(range(1, 15))  # fixed before the run
NEW_GAMEWEEKS = list(range(11, 15))  # not in the first run: shown alone, information only
RIVALS = ("v3", "ep_next", "last5")
FORM_MATCHES = 5
# FPLBench totals of GW1-14 of 2026/27, read from fplbench.com on 2026-12-09 (fixed before the run).
FPLBENCH = {"Solio Analytics": 965, "FPL Review (Premium)": 944, "Fantasy Football Scout": 909,
            "The Fantasy Tool": 894, "Fantasy Football Pundit": 877, "Fantasy Football Hub": 877,
            "Fantasy Football Fix": 874, "FPL Review (Free)": 872, "The Transfer Algorithm": 871, "SmartPlay": 869,
            "Dep La": 866, "FantaLens": 862, "FPL Copilot": 848, "FPL Form": 841, "Drafthound": 832,
            "PLFantasyTool": 828, "FPL Prophet": 825, "What The FPL": 822, "Official FPL API": 786}
# FPLBench totals of GW1-10, read on 2026-11-21 (the first run). GW11-14 = FPLBENCH - FPLBENCH_GW10.
FPLBENCH_GW10 = {"Solio Analytics": 717, "FPL Review (Premium)": 711, "Fantasy Football Scout": 696, "FantaLens": 665,
            "Fantasy Football Pundit": 660, "PLFantasyTool": 660, "FPL Review (Free)": 653, "What The FPL": 652,
            "The Fantasy Tool": 651, "Fantasy Football Fix": 645, "Fantasy Football Hub": 643,
            "The Transfer Algorithm": 640, "Drafthound": 640, "Dep La": 639, "FPL Copilot": 638, "FPL Prophet": 614,
            "FPL Form": 608, "SmartPlay": 602, "Official FPL API": 593}
FPLBENCH_EP_NEXT = "Official FPL API"


def commit():
    """The commit of the code. src/ must have no uncommitted change and no untracked file (this script too)."""
    sha = subprocess.run(["git", "-C", model.ROOT, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(["git", "-C", model.ROOT, "status", "--porcelain", "--untracked-files=normal", "--", "src"],
                           capture_output=True, text=True, check=True)
    changed = dirty.stdout.splitlines()
    if changed:
        raise ValueError(f"uncommitted changes or untracked files in src/ (commit them first): {changed}")
    return sha.stdout.strip()


def use_final():
    """Point the modules at the final files and add 2026/27 as the last test season (one time only)."""
    if FINAL in dict(evaluate.TESTS):
        raise ValueError(f"{FINAL} is already a test season")
    fplcache_features.use_final()
    next_features.use_final()
    chip_test.FC_FEATURES = fplcache_features.FINAL_OUTPUT
    for path in (fplcache_features.FINAL_OUTPUT, next_features.FINAL_PKL):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} is missing: run the steps in the docstring first")
    train = tuple(next_features.SEASONS[:-1])
    if FINAL in train or train[-1] != "2025-26":
        raise ValueError(f"wrong train seasons for {FINAL}: {train}")
    evaluate.TESTS = [*evaluate.TESTS, (FINAL, train)]
    evaluate.LOCKED = "2027-28"  # evaluate.load keeps 2026/27 only in this script


def fpl_events():
    """{gw: event} of the newest saved FPL API copy of 2026/27."""
    files = sorted(glob.glob(os.path.join(model.ROOT, "data", "raw", "fpl_api", FINAL, "*", "bootstrap-static.json")))
    with open(files[-1], encoding="utf-8") as f:  # the dated folders sort by date
        return {int(e["id"]): e for e in json.load(f)["events"]}


def check_rows(data, study):
    """The 2026/27 rows: only finished gameweeks, each with an fplcache copy, and the same rows everywhere."""
    rows = evaluate.season_rows(data, FINAL)
    events = fpl_events()
    gws = sorted(int(g) for g in rows["gw"].unique())
    if gws != GAMEWEEKS or not all(events[g].get("finished") for g in gws):
        raise ValueError(f"{FINAL}: the rows have gameweeks {gws}, the test needs GW{GAMEWEEKS[0]}-{GAMEWEEKS[-1]}, "
                         "all finished")
    missing = sorted(set(gws) - set(chip_test.copies(FINAL)))
    if missing:
        raise ValueError(f"{FINAL}: no fplcache copy for GW {missing} (run fetch.py --fplcache --final)")
    inputs = study.inputs.loc[study.inputs["season"].eq(FINAL)]
    for k in evaluate.KEY:
        if not np.array_equal(inputs[k].to_numpy(), rows[k].to_numpy()):
            raise ValueError(f"{FINAL}: the v4 inputs have other rows ({k})")
    old = pd.read_pickle(os.path.join(model.ROOT, "data", "processed", "next_features.pkl"))
    new = pd.read_pickle(next_features.FINAL_PKL)
    pd.testing.assert_frame_equal(new[new["season"] != FINAL].reset_index(drop=True), old)
    cover = study.inputs.groupby("season")[["fc_ep_next", "mkt_has_odds"]].agg(
        {"fc_ep_next": lambda s: s.notna().mean(), "mkt_has_odds": "mean"})
    print("The share of the rows with ep_next and with the Dixon-Coles odds:\n" + cover.round(3).to_string())
    if cover.loc[FINAL, "fc_ep_next"] < 0.9 or cover.loc[FINAL, "mkt_has_odds"] < 0.9:
        raise ValueError(f"{FINAL}: too few rows with ep_next or odds")
    print(f"{FINAL}: {len(rows)} rows, GW {gws[0]}-{gws[-1]}, a copy for each gameweek")
    return rows, events


def last5(rows, events):
    """The mean points of the last FORM_MATCHES played matches before the deadline of each row's gameweek."""
    played = pd.read_csv(model.PLAYERS, usecols=["season", "code", "kickoff_time", "minutes", "total_points"],
                         low_memory=False)
    played = played[played["minutes"].gt(0) & played["season"].ge("2020-21")].copy()
    played["kickoff_time"] = pd.to_datetime(played["kickoff_time"], utc=True)
    played = played.sort_values("kickoff_time", kind="stable")
    form = {}
    for gw in sorted(rows["gw"].unique()):
        deadline = pd.Timestamp(events[gw]["deadline_time"])
        before = played[played["kickoff_time"] < deadline]
        form[gw] = before.groupby("code")["total_points"].apply(lambda s: s.tail(FORM_MATCHES).mean())
    return np.array([form[g].get(c, 0.0) for g, c in zip(rows["gw"], rows["code"])], dtype=float)


def decide(d):
    """(mean, SE, result) of the gains d (Series on season, gw)."""
    mean = d.mean()
    se = max(d.std(ddof=1) / np.sqrt(len(d)), evaluate.block_se(d, 2))
    result = "BETTER" if mean - 2 * se > 0 else "WORSE" if mean + 2 * se < 0 else "CAN'T TELL"
    return float(mean), float(se), result


def report(week, bench, label):
    """Print and return v4 minus each rival, and the FPLBench rank of each of our models (bench: name -> total)."""
    out = {"rivals": {}, "fplbench": {}}
    print(f"\n{label}: v4 minus each rival (points a gameweek):")
    for x in RIVALS:
        d = (week["v4"] - week[x]).rename("d")
        d.index = pd.MultiIndex.from_product([[FINAL], d.index], names=["season", "gw"])
        mean, se, result = decide(d)
        wins = f"{int((d > 0).sum())}-{int((d < 0).sum())}-{int((d == 0).sum())}"
        out["rivals"][x] = {"mean": mean, "se": se, "result": result, "won_lost_tied": wins}
        print(f"  {x:8s} {mean:+.2f} (2 SE {2 * se:.2f}), weeks won {wins} -> {result}")

    # FPLBench (information only): the rank of each of our models among the 19 public models.
    print(f"FPLBench {label} (information only; the rank of our model among the 19 public models):")
    for m in ("v4", "v3", "ep_next", "last5"):
        total = round(float(week[m].sum()), 9)  # a mean of 6 groups: round, so an equal total is a tie
        rank = 1 + sum(v > total for v in bench.values())
        out["fplbench"][m] = {"total": total, "rank": rank}
        print(f"  {m:8s} {total:6.1f} -> rank {rank} of {len(bench) + 1}")
    gap = float(week["ep_next"].sum()) - bench[FPLBENCH_EP_NEXT]
    out["fplbench"]["ep_next_check"] = gap
    print(f"  Check: our ep_next {week['ep_next'].sum():.1f} vs FPLBench {FPLBENCH_EP_NEXT} "
          f"{bench[FPLBENCH_EP_NEXT]} (gap {gap:+.1f})")
    return out


def main():
    if os.path.exists(STARTED):
        raise SystemExit(f"{STARTED} exists: the final test is done. Do not run it again.")
    sha = commit()
    use_final()
    data, columns = evaluate.load()
    fp = evaluate.fingerprint()
    study = next_model.Backtest(data, columns)
    rows, events = check_rows(data, study)
    cand = study.make_candidate()  # DEFAULT_SUBSET = bsl
    print(f"Final test: commit {sha[:7]}, v4 fingerprint {study.fp}, train seasons {dict(evaluate.TESTS)[FINAL]}",
          flush=True)

    inputs = study.inputs.loc[study.inputs["season"].eq(FINAL)]
    official = pd.read_csv(model.PLAYERS, usecols=[*evaluate.KEY, "total_points"], low_memory=False)
    real = rows[evaluate.KEY].merge(official, on=evaluate.KEY, how="left", validate="one_to_one")["total_points"]
    simple = {"ep_next": (inputs["fc_ep_next"].fillna(0.0).to_numpy(dtype=float), False),
              "last5": (last5(rows, events), True),
              "actual": (real.to_numpy(dtype=float), False)}
    # Part 1: all the predictions. No score is shown, so a stop here does not use up the test.
    group_preds = []
    for g, seeds in enumerate(evaluate.GROUPS):
        past = {}
        for season, train in evaluate.TESTS:  # the walk-forward: the stack weights use the seasons before
            season_data = evaluate.season_rows(data, season)
            base = evaluate.baseline(data, columns, season, seeds, fp)
            if season == FINAL:
                with evaluate.train_seasons(train):
                    v4 = np.asarray(cand(data=data, train=list(train), rows=season_data, columns=columns,
                                         seeds=seeds, base=base.copy(), history=dict(past)), dtype=float)
                if v4.shape != (len(rows),) or not np.isfinite(v4).all():
                    raise ValueError(f"group {g}: a wrong shape or a missing value")
                group_preds.append({"v4": (v4, False), "v3": (base, True), **(simple if g == 0 else {})})
            past[season] = (season_data, base)
        print(f"  group {g}: predictions made", flush=True)

    # Part 2: the scores. From here the test is used up.
    os.makedirs(OUT, exist_ok=True)
    with open(STARTED, "x", encoding="utf-8") as f:
        f.write(f"commit {sha}\n")
    tables = []
    for g, preds in enumerate(group_preds):
        t = evaluate.squad_gws(data, FINAL, preds)
        tables.append(t.melt(id_vars="gw", var_name="model", value_name="points").assign(group=g))
    gws = pd.concat(tables, ignore_index=True)
    gws.to_csv(os.path.join(OUT, "gws.csv"), index=False)

    # The mean of the seed groups in each gameweek (ep_next, last5 and actual have one value).
    week = gws.groupby(["gw", "model"])["points"].mean().unstack("model")
    week["fpl_average"] = [events[g]["average_entry_score"] for g in week.index]
    week["fpl_highest"] = [events[g]["highest_score"] for g in week.index]
    order = ["v4", "v3", "ep_next", "last5", "actual", "fpl_average", "fpl_highest"]
    print("\nEach gameweek (v4 and v3: the mean of 6 seed groups):")
    print(week[order].round(1).to_string())
    print("Total: " + " ".join(f"{m} {week[m].sum():.1f}" for m in order))

    summary = {"commit": sha, "fingerprint": fp, "v4_fingerprint": study.fp, "gameweeks": [int(g) for g in week.index],
               "totals": {m: float(week[m].sum()) for m in order}}
    summary.update(report(week, FPLBENCH, f"GW{GAMEWEEKS[0]}-{GAMEWEEKS[-1]} (THE RESULT)"))
    new = week.loc[NEW_GAMEWEEKS]
    new_bench = {name: total - FPLBENCH_GW10[name] for name, total in FPLBENCH.items()}
    print(f"\nGW{NEW_GAMEWEEKS[0]}-{NEW_GAMEWEEKS[-1]} alone (information only):")
    print("Total: " + " ".join(f"{m} {new[m].sum():.1f}" for m in order))
    summary["new_gameweeks"] = {"gameweeks": NEW_GAMEWEEKS, "totals": {m: float(new[m].sum()) for m in order},
                                **report(new, new_bench, f"GW{NEW_GAMEWEEKS[0]}-{NEW_GAMEWEEKS[-1]} (information only)")}
    with open(SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {SUMMARY}")


if __name__ == "__main__":
    sys.exit(main())
